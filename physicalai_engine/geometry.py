"""Obstacles built from simple solids, shared by the SPH solver and the learned models.

An obstacle is a list of primitives (JSON-friendly dicts). Each primitive is a vertical prism
standing on the floor (or between ``z0`` and ``h``), rotated by ``angle`` (degrees) about z:

    {"kind": "box" | "cylinder" | "wedge", "x": cx, "y": cy, "lx": .., "ly": .., "h": .., "angle": 0,
     "z0": 0, "cut": false}

``box`` fills its lx x ly footprint, ``cylinder`` the inscribed ellipse, ``wedge`` a triangle with
full width at -lx/2 and an edge at +lx/2 (along its own x axis). A primitive with ``cut`` true is
subtracted (holes, windows). The solid is the union of the others minus the union of the cuts.

``random_obstacle`` draws one obstacle of a named class; ``occupancy`` tests points; ``grid_fields``
gives the solid fraction and the signed distance to the surface on a regular grid.
"""
import math

import numpy as np

L_TANK, W_TANK = 3.22, 1.0


def _local(prim, x, y):
    a = math.radians(prim.get("angle", 0.0))
    dx, dy = x - prim["x"], y - prim["y"]
    return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)


def _inside(prim, x, y, z):
    u, v = _local(prim, x, y)
    hx, hy = prim["lx"] / 2, prim["ly"] / 2
    kind = prim["kind"]
    if kind == "box":
        flat = (np.abs(u) <= hx) & (np.abs(v) <= hy)
    elif kind == "cylinder":
        flat = (u / hx) ** 2 + (v / hy) ** 2 <= 1.0
    elif kind == "wedge":
        flat = (np.abs(u) <= hx) & (np.abs(v) <= hy * (hx - u) / (2 * hx))
    else:
        raise ValueError(kind)
    return flat & (z >= prim.get("z0", 0.0)) & (z <= prim["h"])


def occupancy(geom, x, y, z):
    """Boolean array: which points lie inside the obstacle."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    solid = np.zeros(x.shape, bool)
    for p in geom:
        if not p.get("cut"):
            solid |= _inside(p, x, y, z)
    for p in geom:
        if p.get("cut"):
            solid &= ~_inside(p, x, y, z)
    return solid


def bounds(geom):
    """Axis-aligned (lo, hi) corners enclosing every solid primitive."""
    lo, hi = np.array([np.inf] * 3), np.array([-np.inf] * 3)
    for p in geom:
        if p.get("cut"):
            continue
        r = math.hypot(p["lx"], p["ly"]) / 2
        lo = np.minimum(lo, [p["x"] - r, p["y"] - r, p.get("z0", 0.0)])
        hi = np.maximum(hi, [p["x"] + r, p["y"] + r, p["h"]])
    lo[:2] = np.maximum(lo[:2], 0.0)
    hi[:2] = np.minimum(hi[:2], [L_TANK, W_TANK])
    return lo, hi


def grid_fields(geom, nx, ny, nz, ztop, sub=4, clip=0.3):
    """Solid fraction per cell and signed distance (m, negative inside, clipped to +-clip) at cell
    centres, from a ``sub``-times finer sampling of the obstacle."""
    from scipy.ndimage import distance_transform_edt
    dx, dy, dz = L_TANK / nx, W_TANK / ny, ztop / nz
    xs = (np.arange(nx * sub) + 0.5) * dx / sub
    ys = (np.arange(ny * sub) + 0.5) * dy / sub
    zs = (np.arange(nz * sub) + 0.5) * dz / sub
    occ = occupancy(geom, xs[:, None, None], ys[None, :, None], zs[None, None, :])
    frac = occ.reshape(nx, sub, ny, sub, nz, sub).mean((1, 3, 5)).astype(np.float32)
    step = (dx / sub, dy / sub, dz / sub)
    outside = distance_transform_edt(~occ, sampling=step) if occ.any() else np.full(occ.shape, clip)
    inside = distance_transform_edt(occ, sampling=step)
    sdf = np.where(occ, -inside, outside)
    c = sub // 2
    sdf = sdf[c::sub, c::sub, c::sub]
    return frac, np.clip(sdf, -clip, clip).astype(np.float32)


def box_geom(p):
    """The original single-box obstacle of dambreak-v1/v2 parameters."""
    return [dict(kind="box", x=p["obs_x"], y=p["obs_y"], lx=p["obs_lx"], ly=p["obs_ly"], h=p["obs_h"])]


def case_geom(p):
    """The obstacle of a case: its ``geom`` list, else the legacy box/cylinder/wedge parameters."""
    if "geom" in p:
        return p["geom"]
    g = box_geom(p)
    g[0]["kind"] = p.get("shape", "box")
    return g


CLASSES = ("box", "cylinder", "wedge", "u", "plate", "l", "holed", "piers", "random")


def random_obstacle(kind, rng, x, y, h):
    """One obstacle of class ``kind`` centred near (x, y) with height h. Sizes in metres."""
    u = lambda a, b: float(rng.uniform(a, b))
    ang = lambda s: u(-s, s)
    if kind == "box":
        return [dict(kind="box", x=x, y=y, lx=u(0.10, 0.30), ly=u(0.15, 0.50), h=h, angle=ang(30))]
    if kind == "cylinder":
        return [dict(kind="cylinder", x=x, y=y, lx=u(0.12, 0.35), ly=u(0.12, 0.50), h=h, angle=ang(30))]
    if kind == "wedge":
        return [dict(kind="wedge", x=x, y=y, lx=u(0.15, 0.35), ly=u(0.15, 0.50), h=h, angle=ang(40))]
    if kind == "u":
        # A U open towards or away from the water: a back plate and two arms.
        w, d, t = u(0.25, 0.50), u(0.15, 0.30), u(0.05, 0.08)
        s = 1 if rng.random() < 0.5 else -1
        return [dict(kind="box", x=x - s * (d - t) / 2, y=y, lx=t, ly=w, h=h),
                dict(kind="box", x=x, y=y - (w - t) / 2, lx=d, ly=t, h=h),
                dict(kind="box", x=x, y=y + (w - t) / 2, lx=d, ly=t, h=h)]
    if kind == "plate":
        return [dict(kind="box", x=x, y=y, lx=u(0.04, 0.08), ly=u(0.30, 0.70), h=h, angle=ang(35))]
    if kind == "l":
        w, d, t = u(0.25, 0.50), u(0.20, 0.35), u(0.05, 0.10)
        sx, sy = (1 if rng.random() < 0.5 else -1), (1 if rng.random() < 0.5 else -1)
        return [dict(kind="box", x=x, y=y, lx=t, ly=w, h=h),
                dict(kind="box", x=x + sx * (d - t) / 2, y=y + sy * (w - t) / 2, lx=d, ly=t, h=h)]
    if kind == "holed":
        w, t = u(0.35, 0.70), u(0.05, 0.08)
        hw, z0 = u(0.10, 0.25), u(0.0, 0.05)
        return [dict(kind="box", x=x, y=y, lx=t, ly=w, h=h),
                dict(kind="box", x=x, y=y + u(-0.1, 0.1) * w, lx=t + 0.02, ly=hw, h=z0 + u(0.06, 0.6 * h) + 0.04, z0=z0,
                     cut=True)]
    if kind == "piers":
        n = int(rng.integers(2, 4))
        gap, r = u(0.18, 0.30), u(0.06, 0.12)
        shape = "cylinder" if rng.random() < 0.6 else "box"
        ys = y + (np.arange(n) - (n - 1) / 2) * gap
        a = ang(20)
        return [dict(kind=shape, x=x + (yy - y) * math.sin(math.radians(a)), y=float(yy), lx=2 * r, ly=2 * r, h=h)
                for yy in ys]
    if kind == "random":
        prims = []
        for _ in range(int(rng.integers(2, 5))):
            prims.append(dict(kind=str(rng.choice(["box", "cylinder", "wedge"])), x=x + u(-0.15, 0.15),
                              y=y + u(-0.2, 0.2), lx=u(0.06, 0.25), ly=u(0.06, 0.30), h=h * u(0.5, 1.0),
                              angle=u(-90, 90)))
        return prims
    raise ValueError(kind)
