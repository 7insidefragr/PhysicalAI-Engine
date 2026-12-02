"""Local free-surface estimates and a portable output-only ridge model."""
import json
from pathlib import Path
import numpy as np

# Test 02, Fig. 6. Additional locations give spatial examples for training.
PROBES = np.array([(0.992, 0.5), (2.638, 0.5)]
                  + [(x, y) for x in np.linspace(0.22, 3.02, 11) for y in (0.24, 0.5, 0.76)])
FEATURES = ["kernel_height", "height_at_low_threshold", "height_at_high_threshold",
            "column_volume_per_area", "local_envelope"]


def sample_surface(points, spacing, volume, probes=PROBES):
    """Local cubic-kernel occupancy and its uppermost 0.5 isosurface."""
    if not np.isfinite(points).all():
        raise FloatingPointError("Non-finite particle positions")
    support = 2 * spacing
    samples = []
    for xy in probes:
        radius2 = ((points[:, :2] - xy)**2).sum(axis=1)
        nearby = radius2 < support**2
        if not nearby.any():
            samples.append(np.zeros(len(FEATURES)))
            continue
        z = points[nearby, 2]
        dz = spacing / 4
        levels = np.arange(0, z.max() + support + dz, dz)
        q = np.sqrt((levels[:, None] - z)**2 + radius2[nearby]) / support
        kernel = np.where(q <= 0.5, 6*q**3 - 6*q**2 + 1, 2 * np.maximum(1-q, 0)**3)
        occupancy = kernel.sum(axis=1) * (8 * volume / (np.pi * support**3))
        heights = []
        for threshold in (0.5, 0.30, 0.70):
            wet = np.flatnonzero(occupancy >= threshold)
            if len(wet):
                i = wet[-1]
                fraction = (occupancy[i] - threshold) / (occupancy[i] - occupancy[i+1])
                heights.append(levels[i] + dz * fraction)
            else:
                heights.append(0.)
        samples.append(heights + [dz * np.trapz(occupancy), float(z.max())])
    return np.asarray(samples)


def fit(pairs):
    features, targets = [], []
    for coarse, fine in pairs:
        if (not np.array_equal(coarse["time"], fine["time"]) or
                not np.array_equal(coarse["probes"], fine["probes"]) or
                coarse["height"] != fine["height"] or coarse["spacing"] <= fine["spacing"]):
            raise ValueError("Expected aligned, independent coarse/fine trajectories")
        x = coarse["features"].reshape(-1, len(FEATURES))
        y = fine["features"][..., 0].ravel()
        wet = x[:, -1] > 0
        features.append(x[wet])
        targets.append((y - x[:, 0])[wet])
    x, y = np.vstack(features), np.concatenate(targets)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    normalized = (x - mean) / scale
    ridge = 0.01
    weights = np.linalg.solve(normalized.T @ normalized + len(x)*ridge*np.eye(x.shape[1]),
                              normalized.T @ (y - y.mean()))
    return dict(features=FEATURES, mean=mean.tolist(), scale=scale.tolist(),
                weights=weights.tolist(), bias=float(y.mean()), ridge=ridge,
                spacing=float(pairs[0][0]["spacing"]),
                training_heights=[float(c["height"]) for c, _ in pairs])


def predict(features, model):
    if model["features"] != FEATURES:
        raise ValueError("Incompatible surface feature schema")
    normalized = (features - model["mean"]) / model["scale"]
    corrected = features[..., 0] + normalized @ model["weights"] + model["bias"]
    return np.where(features[..., -1] > 0, np.maximum(corrected, 0), 0.)


def read_model(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
