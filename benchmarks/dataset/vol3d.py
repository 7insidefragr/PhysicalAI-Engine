"""Shared loading, geometry and scoring for the 3-D volume-field models (dambreak-v2).

Each case stores ``volume`` (101, 4, 64, 20, 24): liquid volume fraction and the volume-averaged
velocity (u, v, w) in ~5 cm cells up to z = 1.2 m, every 20 ms. The models work on the
volume fraction and the liquid flux (fraction x velocity): unlike the cell velocity, the flux is
zero in air and is not dominated by a few droplets in nearly empty cells. Models are given the first
``CONTEXT`` frames and roll out the remaining frames; scores cover only the predicted frames.
"""
import json
from pathlib import Path

import numpy as np

L, W, ZTOP = 3.22, 1.0, 1.2
NX, NY, NZ = 64, 20, 24
DZ = ZTOP / NZ
CONTEXT = 6  # frames 0..5 (0-100 ms) are given to every model


def obstacle_mask(p, shape=(NX, NY, NZ)):
    """1 where a cell centre lies inside the obstacle box."""
    nx, ny, nz = shape
    xc = (np.arange(nx) + 0.5) * L / nx
    yc = (np.arange(ny) + 0.5) * W / ny
    zc = (np.arange(nz) + 0.5) * ZTOP / nz
    lo = (p["obs_x"] - p["obs_lx"] / 2, p["obs_y"] - p["obs_ly"] / 2)
    hi = (p["obs_x"] + p["obs_lx"] / 2, p["obs_y"] + p["obs_ly"] / 2)
    x, y = np.meshgrid(xc, yc, indexing="ij")
    inbox = (np.abs(x - p["obs_x"]) <= p["obs_lx"] / 2) & (np.abs(y - p["obs_y"]) <= p["obs_ly"] / 2)
    shape = p.get("shape", "box")
    if shape == "cylinder":
        inbox &= ((x - p["obs_x"]) / (p["obs_lx"] / 2)) ** 2 + ((y - p["obs_y"]) / (p["obs_ly"] / 2)) ** 2 <= 1
    elif shape == "wedge":
        inbox &= np.abs(y - p["obs_y"]) <= p["obs_ly"] / 2 * (hi[0] - x) / (hi[0] - lo[0])
    elif shape != "box":
        raise ValueError(shape)
    inz = zc <= p["obs_h"]
    return (inbox[:, :, None] & inz[None, None, :]).astype(np.float32)


def load(folder):
    """{split: [(fraction + flux f32 (T, 4, X, Y, Z), depth f32 (T, X, Y), params)]}."""
    out = {"train": [], "interp": [], "extrap": [], "geometry": []}
    for f in sorted(Path(folder).glob("case-*.npz")):
        d = np.load(f)
        p = json.loads(str(d["params"]))
        if json.loads(str(d["meta"]))["status"] != "ok":
            continue
        vol = d["volume"].astype(np.float32)
        vol[:, 1:] *= vol[:, :1]  # velocity -> liquid flux
        depth = d["heightmap"].astype(np.float32)[::2]  # 10 ms -> 20 ms, same columns as the volume
        out.setdefault(p["split"], []).append((vol, depth, p))
    return out


def score(pred, vol, depth):
    """Relative L2 errors over the predicted frames (CONTEXT..end).

    pred, vol: (T, 4, X, Y, Z); depth: (T, X, Y) particle-counted water depth.
    The depth of a prediction is its volume fraction summed over z.
    """
    s = slice(CONTEXT, None)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    pdepth = pred[s, 0].sum(-1) * DZ
    return dict(fraction=rel(pred[s, 0], vol[s, 0]),
                flux=rel(pred[s, 1:], vol[s, 1:]),
                depth=rel(pdepth, depth[s]),
                depth_from_volume=rel(pdepth, vol[s, 0].sum(-1) * DZ))
