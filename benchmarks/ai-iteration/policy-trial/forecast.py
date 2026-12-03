"""Verify a signed physical prediction directly against raw particle trajectories."""
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_claim(claim, case):
    if not isinstance(claim, dict) or claim.get("quantity") != "mean_water_volume_L":
        raise ValueError("Declare a physical_prediction for mean_water_volume_L")
    if claim.get("comparison") != "candidate_minus_baseline" or claim.get("direction") not in ("increase", "decrease", "unchanged"):
        raise ValueError("Declare the candidate-minus-baseline sign")
    box = np.asarray(claim.get("region_m"), dtype=float)
    domain = np.asarray(case["domain_m"])
    if box.shape != (2, 3) or not np.isfinite(box).all() or not ((box[0] >= domain[0]) & (box[1] <= domain[1]) & (box[1] > box[0])).all():
        raise ValueError("Declare two ordered, in-domain XYZ corners in region_m")
    window = np.asarray(claim.get("window_s"), dtype=float)
    if window.shape != (2,) or not 0 <= window[0] < window[1] <= case["duration_s"]:
        raise ValueError("Declare an inclusive, in-range window_s")
    times = np.arange(round(case["duration_s"] / case["output_interval_s"]) + 1) * case["output_interval_s"]
    ids = np.flatnonzero((times >= window[0] - 1e-9) & (times <= window[1] + 1e-9))
    if len(ids) < 2:
        raise ValueError("At least two saved samples are required")
    return box, times, ids


def mean_volume(path, box, times, ids, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError(f"Particle hash mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(times, data["time"])
        litres = float(data["volume"]) * 1000
        values = []
        for i in ids:
            xyz = data[f"position_{i:05d}"]
            if not np.isfinite(xyz).all():
                raise ValueError("Invalid particle positions")
            values.append(float(((xyz >= box[0]) & (xyz < box[1])).all(axis=1).sum() * litres))
    return float(np.mean(values))


def physical_verdict(claim, case, folder, labels, inputs, tolerance):
    box, times, ids = validate_claim(claim, case)
    repeats = []
    for i in (1, 2):
        values = {}
        for role, label in zip(("baseline", "candidate"), labels):
            name = f"{label}{i}"
            values[role] = mean_volume(folder/(name+".npz"),box,times,ids,inputs[name])
        delta = values["candidate"] - values["baseline"]
        sign = "unchanged" if abs(delta) <= tolerance else ("increase" if delta > 0 else "decrease")
        repeats.append(dict(restart=i, baseline_L=values["baseline"], candidate_L=values["candidate"],
                            delta_L=delta, observed_direction=sign, matches=sign==claim["direction"]))
    matches = sum(r["matches"] for r in repeats)
    return dict(claim=claim, frame_times_s=[round(float(t),9) for t in times[ids]], tolerance_L=tolerance,
                repeats=repeats, status=["failed","mixed","passed"][matches])
