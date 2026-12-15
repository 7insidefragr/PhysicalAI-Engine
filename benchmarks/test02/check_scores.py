"""Recompute Test 02 summary statistics from the archived results.

Standard library only. No solver, checkpoints, or experimental archive required.
Run from any directory with Python 3.9 or newer.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("Coarse SPH", "Coarse SPH + 3D model", "Fine SPH")
GAUGE_METHODS = ("Coarse", "Corrected", "Cost control", "Fine")


def records(path, index, methods, samples):
    """Check the complete method/sample grid before aggregating any values."""
    data = {method: {} for method in methods}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            method, n = row["method"], int(row[index])
            if method not in data or n not in samples or n in data[method]:
                raise ValueError(f"{path.name}: unexpected or duplicate {method}, {index} {n}")
            data[method][n] = row
    for method, rows in data.items():
        missing = set(samples).difference(rows)
        if missing:
            raise ValueError(f"{path.name}: {method} missing {index} {sorted(missing)}")
    return data


def splash_scores(path):
    frames = records(path, "frame", METHODS, range(81))
    for rows in frames.values():
        for n, row in rows.items():
            if not math.isclose(float(row["time_s"]), n / 40, abs_tol=1e-9):
                raise ValueError(f"Unexpected time at frame {n}")
            for region in ("tank", "impact"):
                common = int(row[region + "_intersection"])
                total = int(row[region + "_union"])
                if not 0 <= common <= total:
                    raise ValueError(f"Invalid {region} counts at frame {n}")

    def iou(method, region, start, end):
        # Empty frames contribute zero to both sums. Never average frame IoUs.
        rows = [frames[method][n] for n in range(start, end + 1)]
        union = sum(int(row[region + "_union"]) for row in rows)
        if not union:
            raise ValueError(f"Empty union for {method}, {region}, frames {start}-{end}")
        return sum(int(row[region + "_intersection"]) for row in rows) / union

    return {
        (region, first, last): tuple(iou(m, region, first, last) for m in METHODS[:2])
        for first, last in ((0, 80), (20, 32))
        for region in ("tank", "impact")
    }


def gauge_summary(directory):
    """Match run 1 in both files, then take each column's median separately."""
    runs = records(directory / "repeats.csv", "run", GAUGE_METHODS, range(1, 4))
    first = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    fields = {
        "seconds": ("seconds", 1),
        "h2_cm": ("h2_rmse_m", 100),
        "h4_cm": ("h4_rmse_m", 100),
        "pooled_cm": ("pooled_rmse_m", 100),
    }
    medians = {}
    for method, rows in runs.items():
        medians[method] = {}
        for col, (key, scale) in fields.items():
            values = [float(rows[i][col]) for i in (1, 2, 3)]
            if not all(math.isfinite(x) and x >= 0 for x in values):
                raise ValueError(f"Invalid {col} for {method}")
            if not math.isclose(first[method][key] * scale, values[0], abs_tol=1e-10):
                raise ValueError(f"metrics.json differs from run 1 for {method}, {col}")
            medians[method][col] = statistics.median(values)

    base, model = medians["Coarse"], medians["Corrected"]
    return {
        "reference": "MARIN measurements at H2 and H4",
        "hardware": "NVIDIA RTX 4080 SUPER (CUDA)",
        "sources": {
            "repeats.csv": "Runs 1-3, RMSE in cm and wall time in seconds",
            "metrics.json": "Run 1 only, RMSE in metres and wall time in seconds",
            "simulated.csv": "Run 1 simulated water levels in metres",
        },
        "rmse": "Pool both gauges and all 81 times equally within each run. "
                "Compare reconstructions on the same coarse frames.",
        "timing": "Separate end-to-end runs from model loading and initialization "
                  "through gauge output in memory, excluding training and plotting.",
        "aggregation": "Median of runs 1-3 for each method and column, then compare medians",
        "medians": medians,
        "corrected_vs_coarse": {
            "pooled_rmse_reduction_percent": round(100 * (1 - model["pooled_cm"] / base["pooled_cm"]), 6),
            "wall_time_delta_s": round(model["seconds"] - base["seconds"], 6),
        },
    }


def benchmark_summary(directory=HERE):
    replays = {}
    for backend, filename in (("CUDA", "frames.csv"), ("CPU", "frames-cpu.csv")):
        path = directory / "splash" / filename
        replays[backend] = {
            "source": f"splash/{filename}",
            "iou": [
                dict(region=region, start_s=start / 40, end_s=end / 40, frames=end - start + 1,
                     coarse=round(a, 8), corrected=round(b, 8))
                for (region, start, end), (a, b) in splash_scores(path).items()
            ],
        }
    return {
        "benchmark": "SPHERIC Test 02",
        "scope": "One tank geometry and one held-out fill height",
        "fill_height_m": 0.55,
        "time_s": [0, 2],
        "interval_s": 0.025,
        "gauges": gauge_summary(directory),
        "splash": {
            "reference": "Fine SPH simulation, one trajectory pair per backend",
            "metric": "Sum wet-cell intersections divided by sum of unions, inclusive times",
            "replays": replays,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the machine-readable summary")
    args = parser.parse_args()
    summary = benchmark_summary()
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return

    print("SPHERIC Test 02 | 0.55 m | archived data | no simulation")
    gauges = summary["gauges"]
    print("\nCUDA | pooled H2 + H4 RMSE vs experiment | median of 3 runs")
    for method, values in gauges["medians"].items():
        print(f"{method:14} {values['pooled_cm']:.2f} cm    {values['seconds']:.2f} s")
    delta = gauges["corrected_vs_coarse"]
    print(f"RMSE reduction {delta['pooled_rmse_reduction_percent']:.2f}%  "
          f"Difference in median wall times {delta['wall_time_delta_s']:+.2f} s")
    print("metrics.json agrees with run 1 of repeats.csv after m to cm conversion.")
    for backend, replay in summary["splash"]["replays"].items():
        print(f"\n{backend:4} | 3D IoU vs fine SPH          Coarse    Corrected")
        for row in replay["iou"]:
            print("{region:6} {start_s:.2f}-{end_s:.2f} s ({frames} frames)"
                  "    {coarse:.4f}    {corrected:.4f}".format(**row))


if __name__ == "__main__":
    main()
