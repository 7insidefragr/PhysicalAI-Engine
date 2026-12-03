"""Fit and apply a local 3-D occupancy residual to exported WCSPH particle frames."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .trajectory import Trajectory

PITCH = .025
SHAPE = (129, 40, 48)
LEVEL = .5
AXES = [(np.arange(n) + .5) * PITCH for n in SHAPE]
X, Y, Z = np.ix_(*AXES)
OBSTACLE = (abs(X - .744) < .0805) & (Y >= .295) & (Y <= .698) & (Z <= .161)
IMPACT = (abs(X - .744) < .4) & (abs(Y - .5) < .35) & (Z >= .161)
FEATURES = ["local", "wide", "wider", "vertical_gradient", "curvature",
            "local_squared", "wide_squared", "local_times_wide"]


def occupancy(points, spacing, volume, *, obstacle=OBSTACLE):
    """Cloud-in-cell volume deposition followed by a resolution-scaled Gaussian."""
    cells = points / PITCH - .5
    lower = np.floor(cells).astype(np.int32)
    fraction = cells - lower
    deposit = np.zeros(SHAPE, np.float32)
    dims = np.asarray(SHAPE)
    for offset in np.ndindex(2, 2, 2):
        index = lower + offset
        keep = ((index >= 0) & (index < dims)).all(1)
        index = index[keep]
        weights = np.where(offset, fraction[keep], 1 - fraction[keep]).prod(1)
        np.add.at(deposit, tuple(index.T), weights * (volume / PITCH**3))
    field = gaussian_filter(deposit, .58 * spacing / PITCH, mode="constant")
    field[obstacle] = 0
    return field


def channels(field):
    wide = gaussian_filter(field, 1.8, mode="constant")
    wider = gaussian_filter(field, 3.6, mode="constant")
    dz = np.gradient(wide, axis=2)
    curvature = field - 2 * wide + wider
    return [field, wide, wider, dz, curvature, field**2, wide**2, field*wide]


def aligned(coarse, fine):
    if (not np.array_equal(coarse.time, fine.time) or coarse.height != fine.height
            or coarse.spacing <= fine.spacing):
        raise ValueError("Coarse/fine replays need matching depths and times, and distinct spacings")


def train(pairs):
    rng = np.random.default_rng(1729)
    gram = np.zeros((len(FEATURES), len(FEATURES)))
    rhs = np.zeros(len(FEATURES))
    n = 0
    metadata = []
    for cpath, fpath in pairs:
        with Trajectory(cpath) as coarse, Trajectory(fpath) as fine:
            aligned(coarse, fine)
            metadata.append((coarse.height, coarse.spacing, fine.spacing))
            if metadata[0][1:] != metadata[-1][1:]:
                raise ValueError("All pairs must use the same two spacings")
            for i in range(len(coarse.time)):
                base = occupancy(coarse.frame(i), coarse.spacing, coarse.volume)
                target = occupancy(fine.frame(i), fine.spacing, fine.volume)
                fields = channels(base)
                # Sample the wet body and its vicinity, excluding empty space far from water.
                candidates = np.flatnonzero((fields[2] > .005) & ~OBSTACLE)
                idx = rng.choice(candidates, min(4096, len(candidates)), replace=False)
                design = np.stack([f.ravel()[idx] for f in fields], axis=1).astype(np.float64)
                gram += design.T @ design
                rhs += design.T @ (target - base).ravel()[idx]
                n += len(idx)
    if not n:
        raise ValueError("No wet training voxels")
    ridge = .0002
    weights = np.linalg.solve(gram / n + ridge*np.eye(len(FEATURES)), rhs / n)
    return dict(kind="occupancy_residual_v1", pitch=PITCH, shape=list(SHAPE), level=LEVEL,
                features=FEATURES, weights=weights.tolist(), ridge=ridge, training_voxels=n,
                training_depths=[m[0] for m in metadata], coarse_spacing=metadata[0][1],
                fine_spacing=metadata[0][2])


def load_model(path, spacing):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if (model.get("kind") != "occupancy_residual_v1" or model.get("features") != FEATURES
            or model.get("shape") != list(SHAPE) or model.get("pitch") != PITCH
            or model.get("level") != LEVEL or not np.isclose(model["coarse_spacing"], spacing)):
        raise ValueError("Incompatible volumetric checkpoint, grid or coarse spacing")
    weights = np.asarray(model["weights"])
    if weights.shape != (len(FEATURES),) or not np.isfinite(weights).all():
        raise ValueError("Invalid volumetric weights")
    return model


def reconstruct(base, model, *, obstacle=OBSTACLE):
    corrected = base.copy()
    for weight, field in zip(model["weights"], channels(base)):
        corrected += weight * field
    corrected[obstacle] = 0
    return np.maximum(corrected, 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", nargs=2, required=True, action="append", metavar=("COARSE", "FINE"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = train(a.pair)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
