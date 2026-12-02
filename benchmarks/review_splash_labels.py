"""Draw the published annotation protocol on the right-hand camera frames of the original movie."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / "test02/calibration/evidence"
COLORS = {
    "base": "#f3c37c",
    "tongue": "#27ded0",
    "droplet": "#da72b9",
    "gap": "#faf6c1",
    "unknown": "#96a0b4",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "marin.json")
    parser.add_argument("--movie", type=Path, help="Optional original SPHERIC_Test2_animation.mpg")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    evidence = json.loads(a.labels.read_text())
    x0, y0, x1, y1 = evidence["crop"]
    width, height = x1 - x0, y1 - y0
    frames = {f["movie_frame"]: f for f in evidence["frames"]}
    photos = {}
    if a.movie:
        if hashlib.sha256(a.movie.read_bytes()).hexdigest() != evidence["movie_sha256"]:
            raise ValueError("Unexpected movie checksum")
        reader = imageio_ffmpeg.read_frames(str(a.movie), output_params=["-vsync", "0"])
        try:
            size = next(reader)["size"]
            for i, buf in enumerate(reader):
                if i in frames:
                    photos[i] = Image.fromarray(
                        np.frombuffer(buf, np.uint8).reshape(size[1], size[0], 3)
                    ).crop(evidence["crop"])
                if i >= max(frames):
                    break
        finally:
            reader.close()
        if photos.keys() != frames.keys():
            raise ValueError("Missing annotated movie frames")
    sheet = Image.new("RGB", (2 * width, (height + 33) * ((len(frames) + 1) // 2) + 54), "#172933")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (10, 5), "MARIN   /   visible plume annotations", font=ImageFont.load_default(size=18)
    )
    draw.text(
        (10, 30),
        "Teal: plume core + partial flank   |   Gold: base   |   Grey: occlusion   |   Droplet gaps: unresolved",
    )
    for j, (n, obs) in enumerate(frames.items()):
        im = photos.get(n, Image.new("RGB", (width, height), "#243945")).copy()
        layer = ImageDraw.Draw(im, "RGBA")
        for key, color in COLORS.items():
            shapes = obs[key] if key == "unknown" else [obs[key]]
            for shape in shapes:
                if shape:
                    layer.polygon(
                        [tuple(p) for p in shape], outline=color, fill=color + "35", width=2
                    )
        layer.line([tuple(p) for p in obs["flank_trace"]], fill="#a0ffeb", width=2)
        left, top = j % 2 * width, 54 + j // 2 * (height + 33)
        sheet.paste(im, (left, top))
        draw.text((left + 8, top + height + 6), f"frame {n}    t ~ {obs['time_s']:.2f} s")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)


if __name__ == "__main__":
    main()
