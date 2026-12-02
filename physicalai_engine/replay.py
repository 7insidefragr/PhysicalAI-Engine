"""Render a particle or isosurface replay with a fixed physical camera and time axis."""
import argparse
import csv
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label, map_coordinates
from skimage.measure import marching_cubes

from .detail import IMPACT, LEVEL, PITCH, SHAPE, aligned, load_model, occupancy, reconstruct
from .trajectory import Trajectory

PANEL = 424
HEIGHT = 374
BG = (15, 33, 41)
TEXT = (229, 240, 238)
MUTED = (167, 195, 195)
WATER = np.array([73, 182, 201])
BLOCK = np.array([244, 159, 86])
RIGHT = np.array([.94, -.342, 0])
UP = np.array([.153, .421, .894])
NEAR = np.cross(RIGHT, UP)
Z_LIMIT = SHAPE[2] * PITCH


def project(xyz, left):
    return np.stack([left + 52 + 113 * (xyz @ RIGHT),
                     308 - 113 * (xyz @ UP)], axis=-1)


def text(draw, xy, value, size, color=TEXT):
    draw.text(xy, value, fill=color, font=ImageFont.load_default(size=size))


def box_mesh():
    x0, x1 = .744 - .0805, .744 + .0805
    verts = np.array([(x, y, z) for x in (x0, x1) for y in (.295, .698) for z in (0, .161)])
    faces = [(0,2,3,1), (4,5,7,6), (0,1,5,4), (2,6,7,3), (1,3,7,5)]
    return verts[np.array([(a,b,c) for a,b,c,d in faces] + [(a,c,d) for a,b,c,d in faces])]


def mesh_primitives(field):
    if field.max() <= LEVEL:
        return np.empty((0, 3, 3), np.float32)
    # Zero padding closes the mesh at the tank floor and at the cropped ROI.
    verts, faces, _, _ = marching_cubes(np.pad(field, 1), level=LEVEL, allow_degenerate=False)
    return ((verts - .5) * PITCH)[faces]


def draw_scene(draw, left, field, xyz, particles, spray):
    corners = np.array([[0,0,0], [3.22,0,0], [3.22,1,0], [0,1,0]])
    draw.polygon([tuple(p) for p in project(corners, left)], fill=(30, 53, 61))
    for x in np.linspace(0, 3.22, 9):
        line = project(np.array([[x,0,0], [x,1,0]]), left)
        draw.line([tuple(p) for p in line], fill=(51, 75, 80))
    block = box_mesh()
    fluid = np.empty((0,3,3)) if particles else mesh_primitives(field)
    triangles = np.concatenate((fluid, block))
    colors = np.vstack((np.tile(WATER, (len(fluid), 1)), np.tile(BLOCK, (len(block), 1))))
    normal = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    shade = .45 + .55 * abs(normal @ np.array([-.30, -.46, .835]))
    colors = np.clip(colors * shade[:,None] + 7, 0, 255).astype(np.uint8).tolist()
    faces = project(triangles, left).reshape(-1,6).astype(int).tolist()
    depth = triangles.mean(axis=1) @ NEAR
    points = np.empty((0, 3))
    if particles:
        points = xyz[xyz[:, 2] <= Z_LIMIT]
    elif spray:
        values = map_coordinates(field, (xyz / PITCH - .5).T, order=1, mode="constant")
        points = xyz[(values < LEVEL) & (xyz[:, 2] > .161) & (xyz[:, 2] < Z_LIMIT)]
    xy = project(points, left).astype(int).tolist()
    for index in np.argsort(np.r_[depth, points @ NEAR]):
        if index < len(faces):
            draw.polygon(faces[index], fill=tuple(colors[index]))
        else:
            u,v = xy[index-len(faces)]
            draw.ellipse((u-1,v-1,u+1,v+1), fill=(111,205,219))


def compare(frame, t, method, estimate, target):
    mask, truth = estimate >= LEVEL, target >= LEVEL
    row = dict(frame=frame, time_s=float(t), method=method)
    for name, region in (("tank", np.s_[:]), ("impact", IMPACT)):
        a, b = mask[region], truth[region]
        row[name+"_intersection"] = int(np.count_nonzero(a & b))
        row[name+"_union"] = int(np.count_nonzero(a | b))
    # Splash height attached to the largest liquid body inside the defined impact region.
    components, n = label(mask)
    tongue = np.empty(0, dtype=int)
    if n:
        main = np.bincount(components.ravel())[1:].argmax() + 1
        tongue = np.where((components == main) & IMPACT)[2]
    row["connected_tip_m"] = (float(tongue.max()) + .5)*PITCH if tongue.size else ""
    return row


def render(path, output, fine_path=None, model_path=None, particles=False, fps=16, scores=None, poster=None, spray=False):
    if not 1 <= fps <= 120:
        raise ValueError("FPS must be between 1 and 120")
    if spray and (particles or model_path or fine_path):
        raise ValueError("Sparse particle overlay is for a single raw surface replay")
    if particles and model_path:
        raise ValueError("The detail checkpoint outputs a volume; use surface mode")
    if scores and (not fine_path or particles):
        raise ValueError("Scores require a fine reference in surface mode")
    if Path(output).suffix.lower() != ".mp4":
        raise ValueError("Use an .mp4 output")
    paths = [Path(p).resolve() for p in (path, fine_path, model_path, output, scores, poster) if p]
    if len(paths) != len(set(paths)):
        raise ValueError("Inputs and outputs need distinct paths")
    with ExitStack() as stack:
        coarse = stack.enter_context(Trajectory(path))
        fine = stack.enter_context(Trajectory(fine_path)) if fine_path else None
        if fine:
            aligned(coarse, fine)
        model = load_model(model_path, coarse.spacing) if model_path else None
        if scores and model and (coarse.height in model["training_depths"]
                                 or not np.isclose(fine.spacing, model["fine_spacing"])):
            raise ValueError("Scores require a held-out depth and the trained target spacing")
        titles = ["Coarse SPH" if fine or model else "SPH"]
        if model:
            titles.append("Coarse SPH + 3D model")
        if fine:
            titles.append("Fine SPH")
        size = (PANEL * len(titles), HEIGHT)
        # The detail camera covers 1.20 m. The particle inset uses a fixed full-run scale.
        zmax = Z_LIMIT
        if particles:
            for traj in [coarse] + ([fine] if fine else []):
                zmax = max(zmax, max(float(traj.frame(i)[:,2].max()) for i in range(len(traj.time))))
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=output.parent, suffix=".mp4")
        os.close(fd)
        stack.callback(Path(name).unlink, missing_ok=True)
        writer = imageio_ffmpeg.write_frames(name, size, fps=fps, codec="libx264", macro_block_size=1,
                                             output_params=["-crf", "22", "-movflags", "+faststart"])
        writer.send(None)
        stack.callback(writer.close)
        rows = []
        cover = int(abs(coarse.time - .65).argmin())
        for i, t in enumerate(coarse.time):
            cxyz = coarse.frame(i)
            base = None if particles else occupancy(cxyz, coarse.spacing, coarse.volume)
            cases = [(base, cxyz)]
            if model:
                cases.append((reconstruct(base, model), cxyz))
            if fine:
                fxyz = fine.frame(i)
                target = None if particles else occupancy(fxyz, fine.spacing, fine.volume)
                cases.append((target, fxyz))
            image = Image.new("RGB", size, BG)
            draw = ImageDraw.Draw(image)
            text(draw, (17, 8), "SPHERIC 02   /   Dam break", 20)
            text(draw, (size[0]-113, 12), f"t = {t:.3f} s", 17, (255,202,142))
            for j, (title, (field, xyz)) in enumerate(zip(titles, cases)):
                left = j*PANEL
                if j:
                    draw.line((left,49,left,HEIGHT-15), fill=(57,78,84))
                text(draw, (left+17,54), title, 20)
                draw_scene(draw, left, field, xyz, particles, spray)
                if particles:
                    dots = np.column_stack([left+PANEL-101 + xyz[:,0]*24,
                                            158 - xyz[:,2]*(65/zmax)]).astype(int)
                    draw.point([tuple(p) for p in dots], fill=(133,202,217))
                    text(draw, (left+PANEL-110,161), f"0-{zmax:.1f} m", 12, MUTED)
                text(draw, (left+17,333), f"{len(xyz):,} input particles", 15, MUTED)
                if spray:
                    text(draw, (left+17,353), "Points: dilute spray within 1.20 m", 13, MUTED)
                if scores:
                    row = compare(i,t,title,field,target)
                    row.update(input_above_1p2m=int((xyz[:,2] > Z_LIMIT).sum()),
                               input_max_z_m=float(xyz[:,2].max()))
                    rows.append(row)
            writer.send(np.asarray(image))
            if poster and i == cover:
                Path(poster).parent.mkdir(parents=True, exist_ok=True)
                image.save(poster)
        writer.close()
        if not Path(name).stat().st_size:
            raise RuntimeError("Video encoder produced an empty file")
        os.replace(name, output)
        if scores:
            Path(scores).parent.mkdir(parents=True, exist_ok=True)
            with Path(scores).open("w", newline="", encoding="utf-8") as stream:
                table = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
                table.writeheader()
                table.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", type=Path)
    p.add_argument("--fine", type=Path, help="Optional independently integrated fine replay")
    p.add_argument("--model", type=Path, help="Optional volumetric checkpoint")
    p.add_argument("--particles", action="store_true", help="Render raw positions and an all-height inset")
    p.add_argument("--spray", action="store_true", help="Overlay dilute raw particles above block height in a single surface view")
    p.add_argument("--fps", type=int, default=16, help="Playback speed; timestamps stay in physical seconds")
    p.add_argument("--scores", type=Path, help="CSV of per-frame overlap counts and connected splash heights")
    p.add_argument("--poster", type=Path, help="Save the frame nearest 0.65 physical seconds")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(a.trajectory, a.out, a.fine, a.model, a.particles, a.fps, a.scores, a.poster, a.spray)


if __name__ == "__main__":
    main()
