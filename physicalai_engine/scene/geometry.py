"""Geometry sources for scene specs: STL/OBJ/STEP meshes and analytic primitives.

Every shape exposes the same small interface:

* ``bounds``      -> (lo, hi) world-space axis-aligned box, metres
* ``inside(p)``   -> bool mask for an (N, 3) array of points (needs a closed shape)
* ``closed``      -> True when ``inside`` is meaningful
* ``surface(s)``  -> points on the surface, roughly ``s`` apart (meshes only)

Only NumPy is required. STEP/IGES import uses the optional ``gmsh`` package.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}
MESH_SUFFIXES = {".stl": "stl", ".obj": "obj", ".step": "step", ".stp": "step",
                 ".iges": "iges", ".igs": "iges"}


class GeometryError(ValueError):
    """A geometry file could not be read or is unusable. ``code`` is machine-readable."""

    def __init__(self, code, message, hint=""):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


# --------------------------------------------------------------------------- readers

def read_stl(path):
    """Return (F, 3, 3) float64 triangles from an ASCII or binary STL file."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * count == len(data):
            record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(data, record, count, 84)["v"].astype(np.float64)
    text = data.decode("utf-8", errors="replace")
    if "vertex" not in text:
        raise GeometryError("stl_unreadable", f"{path}: not a valid ASCII or binary STL file",
                            "Export the part again as STL (binary or ASCII).")
    values = [line.split()[1:4] for line in text.splitlines() if line.strip().startswith("vertex")]
    vertices = np.asarray(values, dtype=np.float64)
    if len(vertices) % 3:
        raise GeometryError("stl_unreadable", f"{path}: vertex count is not a multiple of 3")
    return vertices.reshape(-1, 3, 3)


def read_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            index = [int(p.split("/")[0]) for p in parts[1:]]
            index = [i - 1 if i > 0 else len(vertices) + i for i in index]
            faces.extend([index[0], index[k], index[k + 1]] for k in range(1, len(index) - 1))
    if not faces:
        raise GeometryError("obj_unreadable", f"{path}: no faces found in OBJ file")
    return np.asarray(vertices)[np.asarray(faces)]


def read_cad(path, tolerance):
    """Tessellate a STEP/IGES file with gmsh. ``tolerance`` is the target edge length in file units."""
    try:
        import gmsh
    except Exception as error:  # pragma: no cover - depends on optional install
        raise GeometryError(
            "cad_backend_missing", f"Reading {Path(path).suffix} files needs the optional 'gmsh' package ({error})",
            "Install it with `pip install gmsh` (or `pip install physicalai-engine[cad]`), "
            "or export the part as STL and reference the .stl file instead.") from error
    initialized = gmsh.isInitialized()
    if not initialized:
        gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("scene-import")
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(tolerance))
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(tolerance) / 4)
        gmsh.model.mesh.generate(2)
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        lookup = {tag: i for i, tag in enumerate(node_tags)}
        coords = coords.reshape(-1, 3)
        triangles = []
        for kind, tags, nodes in zip(*gmsh.model.mesh.getElements(2)):
            if kind == 2:  # 3-node triangle
                triangles.append(np.vectorize(lookup.get)(nodes.reshape(-1, 3)))
        gmsh.model.remove()
    except GeometryError:
        raise
    except Exception as error:
        raise GeometryError("cad_unreadable", f"{path}: gmsh could not tessellate the CAD file ({error})",
                            "Check the file opens in a CAD tool, or export it as STL.") from error
    finally:
        if not initialized:
            gmsh.finalize()
    if not triangles:
        raise GeometryError("cad_unreadable", f"{path}: CAD file contains no surfaces")
    return coords[np.vstack(triangles)]


# --------------------------------------------------------------------------- transforms

def rotation_matrix(degrees):
    """Extrinsic rotations about world X, then Y, then Z (degrees)."""
    rx, ry, rz = np.radians(degrees)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return z @ y @ x


def apply_transform(points, unit="m", transform=None):
    """File units -> metres, then scale, rotate about the origin, translate (metres)."""
    transform = transform or {}
    scale = np.broadcast_to(np.asarray(transform.get("scale", 1.0), float), (3,))
    out = points * UNIT_SCALE[unit] * scale
    out = out @ rotation_matrix(transform.get("rotate_deg", [0, 0, 0])).T
    return out + np.asarray(transform.get("translate", [0, 0, 0]), float)


# --------------------------------------------------------------------------- shapes

class Mesh:
    def __init__(self, triangles, name=""):
        tri = np.asarray(triangles, float)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        self.triangles = tri[area > 0]
        self.name = name
        if not len(self.triangles):
            raise GeometryError("mesh_empty", f"{name}: mesh has no non-degenerate triangles")
        if not np.isfinite(self.triangles).all():
            raise GeometryError("mesh_nonfinite", f"{name}: mesh contains NaN or infinite coordinates")
        flat = self.triangles.reshape(-1, 3)
        self.bounds = (flat.min(0), flat.max(0))
        self.closed, self.open_edges = self._watertight()

    def _watertight(self):
        flat = self.triangles.reshape(-1, 3)
        extent = float(np.max(self.bounds[1] - self.bounds[0])) or 1.0
        keys = np.round(flat / (extent * 1e-7)).astype(np.int64)
        _, vid = np.unique(keys, axis=0, return_inverse=True)
        faces = vid.reshape(-1, 3)
        edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        bad = int(np.sum(counts != 2))
        return bad == 0, bad

    @property
    def area(self):
        t = self.triangles
        return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())

    @property
    def volume(self):
        t = self.triangles
        return float(abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6)

    def inside(self, points, chunk=4_000_000):
        """Ray-parity test along +z. Points sharing an (x, y) column reuse one intersection pass."""
        points = np.asarray(points, float)
        result = np.zeros(len(points), bool)
        lo, hi = self.bounds
        box = np.all((points >= lo) & (points <= hi), axis=1)
        if not box.any():
            return result
        candidates = np.flatnonzero(box)
        extent = float(np.max(hi - lo)) or 1.0
        # A tiny irrational offset keeps rays off shared edges of axis-aligned CAD faces.
        jitter = np.array([0.31830988, 0.57721566]) * extent * 1e-9
        xy = points[candidates, :2] + jitter
        columns, column_of = np.unique(np.round(xy, 12), axis=0, return_inverse=True)
        column_of = column_of.ravel()
        t = self.triangles
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        tri_lo, tri_hi = t[:, :, :2].min(1), t[:, :, :2].max(1)
        crossings_z = [[] for _ in range(len(columns))]
        step = max(1, chunk // max(1, len(t)))
        for start in range(0, len(columns), step):
            col = columns[start:start + step]
            near = ((col[:, None, 0] >= tri_lo[None, :, 0]) & (col[:, None, 0] <= tri_hi[None, :, 0]) &
                    (col[:, None, 1] >= tri_lo[None, :, 1]) & (col[:, None, 1] <= tri_hi[None, :, 1]))
            ci, ti = np.nonzero(near)
            if not len(ci):
                continue
            p = col[ci]
            v0, v1, v2 = a[ti, :2], b[ti, :2], c[ti, :2]
            d = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
            ok = np.abs(d) > 1e-30
            d = np.where(ok, d, 1.0)
            l0 = ((v1[:, 1] - v2[:, 1]) * (p[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (p[:, 1] - v2[:, 1])) / d
            l1 = ((v2[:, 1] - v0[:, 1]) * (p[:, 0] - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (p[:, 1] - v2[:, 1])) / d
            l2 = 1 - l0 - l1
            hit = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            z = l0 * a[ti, 2] + l1 * b[ti, 2] + l2 * c[ti, 2]
            for k, zk in zip(ci[hit] + start, z[hit]):
                crossings_z[k].append(zk)
        z_points = points[candidates, 2]
        order = np.argsort(column_of, kind="stable")
        splits = np.searchsorted(column_of[order], np.arange(len(columns) + 1))
        for k, zs in enumerate(crossings_z):
            if zs:
                members = order[splits[k]:splits[k + 1]]
                above = (np.asarray(zs)[None, :] > z_points[members, None]).sum(1)
                result[candidates[members]] = above % 2 == 1
        return result

    def surface(self, spacing):
        """Barycentric sampling of every triangle, then thinning to one point per ``spacing/2`` voxel."""
        pts = []
        for tri in self.triangles:
            n = max(1, int(math.ceil(max(np.linalg.norm(tri[1] - tri[0]), np.linalg.norm(tri[2] - tri[1]),
                                         np.linalg.norm(tri[0] - tri[2])) / spacing)))
            i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
            keep = i + j <= n
            u, v = i[keep] / n, j[keep] / n
            pts.append(tri[0] + u[:, None] * (tri[1] - tri[0]) + v[:, None] * (tri[2] - tri[0]))
        pts = np.vstack(pts)
        _, first = np.unique(np.floor(pts / (0.5 * spacing)).astype(np.int64), axis=0, return_index=True)
        return pts[np.sort(first)]


class Box:
    closed = True
    open_edges = 0

    def __init__(self, lo, hi, name=""):
        self.lo, self.hi, self.name = np.asarray(lo, float), np.asarray(hi, float), name
        self.bounds = (self.lo, self.hi)
        self.volume = float(np.prod(self.hi - self.lo))

    def inside(self, points):
        return np.all((points >= self.lo) & (points <= self.hi), axis=1)


class Cylinder:
    closed = True
    open_edges = 0

    def __init__(self, base_center, radius, height, axis="z", name=""):
        self.c, self.r, self.h, self.name = np.asarray(base_center, float), float(radius), float(height), name
        self.k = "xyz".index(axis)
        lo, hi = self.c - self.r, self.c + self.r
        lo[self.k], hi[self.k] = self.c[self.k], self.c[self.k] + self.h
        self.bounds = (lo, hi)
        self.volume = math.pi * self.r ** 2 * self.h

    def inside(self, points):
        d = points - self.c
        along = d[:, self.k]
        radial = np.delete(d, self.k, axis=1)
        return (along >= 0) & (along <= self.h) & ((radial ** 2).sum(1) <= self.r ** 2)


def load_shape(source, base_dir, spacing=None, name=""):
    """Build a world-space shape from a ``source`` object of the scene spec."""
    kind = source["type"]
    if kind == "box":
        return Box(source["min"], source["max"], name)
    if kind == "cylinder":
        return Cylinder(source["base_center"], source["radius"], source["height"], source.get("axis", "z"), name)
    path = Path(source["path"])
    if not path.is_absolute():
        path = Path(base_dir) / path
    if not path.is_file():
        raise GeometryError("file_not_found", f"Geometry file not found: {path}",
                            "Paths are relative to the scene file's folder. Check the file name and extension.")
    suffix = MESH_SUFFIXES.get(path.suffix.lower())
    if suffix is None:
        raise GeometryError("unsupported_format", f"{path.name}: unsupported geometry format '{path.suffix}'",
                            "Use .stl, .obj, .step/.stp or .iges/.igs.")
    unit = source.get("unit", "m")
    if suffix == "stl":
        tri = read_stl(path)
    elif suffix == "obj":
        tri = read_obj(path)
    else:
        target = (spacing or 0.02) / UNIT_SCALE[unit]
        tri = read_cad(path, target)
    shape = tri.shape
    tri = apply_transform(tri.reshape(-1, 3), unit, source.get("transform")).reshape(shape)
    return Mesh(tri, name or path.name)


def describe(source, base_dir="."):
    """Facts an agent needs before placing fluid next to a CAD part: bounds, size, closedness."""
    raw = dict(source)
    shape = load_shape(raw, base_dir, name=raw.get("path", raw["type"]))
    lo, hi = shape.bounds
    info = dict(type=raw["type"], bounds_m={"min": lo.round(6).tolist(), "max": hi.round(6).tolist()},
                size_m=(hi - lo).round(6).tolist(), closed=bool(shape.closed))
    if isinstance(shape, Mesh):
        info.update(triangles=int(len(shape.triangles)), open_edges=int(shape.open_edges),
                    surface_area_m2=round(shape.area, 6))
        if shape.closed:
            info["volume_m3"] = round(shape.volume, 9)
        size = float(np.max(hi - lo))
        if raw.get("unit", "m") == "m" and size > 20:
            info["unit_hint"] = (f"The part is {size:.1f} m across in metres. CAD exports are often in millimetres: "
                                 "if so set \"unit\": \"mm\".")
        elif raw.get("unit", "m") == "mm" and size < 0.005:
            info["unit_hint"] = "The part is under 5 mm across. If the file is already in metres set \"unit\": \"m\"."
    else:
        info["volume_m3"] = round(shape.volume, 9)
    return info


def write_stl(path, triangles, name="part"):
    """Write an ASCII STL (used by examples and tests)."""
    lines = [f"solid {name}"]
    for tri in np.asarray(triangles, float):
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        n = n / (np.linalg.norm(n) or 1)
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n    outer loop")
        lines += [f"      vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}" for v in tri]
        lines.append("    endloop\n  endfacet")
    lines.append(f"endsolid {name}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def box_triangles(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1],
                   lo[2] if i & 4 == 0 else hi[2]] for i in range(8)])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return np.array([[c[q[0]], c[q[i]], c[q[i + 1]]] for q in quads for i in (1, 2)])


def cylinder_triangles(base_center, radius, height, segments=48):
    c = np.asarray(base_center, float)
    ang = np.linspace(0, 2 * np.pi, segments + 1)[:-1]
    ring = np.stack([np.cos(ang) * radius, np.sin(ang) * radius, np.zeros_like(ang)], 1) + c
    top = ring + [0, 0, height]
    bottom_c, top_c = c, c + [0, 0, height]
    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        tris += [[ring[i], ring[j], top[j]], [ring[i], top[j], top[i]],
                 [bottom_c, ring[j], ring[i]], [top_c, top[i], top[j]]]
    return np.array(tris)
