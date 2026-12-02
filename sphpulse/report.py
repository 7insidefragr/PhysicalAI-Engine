"""Compare independently stepped trajectories to the MARIN gauge measurements."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xlrd

from .surface import predict, read_model

ARCHIVE = ("https://9449af45-2363-44f6-8b03-03b6b7c2aee5.usrfiles.com"
           "/archives/9449af_6ce73873d6d04315853e481c337dbfca.zip")
SHA256 = "a2ad06e367f61c70351f3d66a8dc5041b53972e3a3aecebde0e06efdd62bf6d1"
COLORS = {"Experiment": "#172c3d", "Coarse": "#c06d16", "Corrected": "#127284",
          "Fine": "#8457a1", "Cost control": "#677581"}


def observations(path):
    raw = path.read_bytes() if path else urllib.request.urlopen(ARCHIVE, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected test archive checksum")
    with ZipFile(io.BytesIO(raw)) as z:
        book = xlrd.open_workbook(file_contents=z.read("test_case_2_exp_data.xls"))
    sheet = book.sheet_by_name("Experimental_data")
    labels = sheet.row_values(0)
    return np.column_stack([sheet.col_values(labels.index(name), 1)
                            for name in ("Time (s)", "H2 (m)", "H4 (m)")])


def events(t, h):
    # H2 starts dry. Two consecutive wet frames reject an isolated splash.
    hits = np.flatnonzero((h[:-1] >= 0.02) & (h[1:] >= 0.02))
    if not len(hits):
        return None, None, None
    first = hits[0]
    # First resolved crest followed by at least 15 mm drawdown.
    crest = first
    for i in range(first + 1, len(h)):
        if h[i] > h[crest]:
            crest = i
        if h[crest] - h[i] >= .015:
            return float(t[first]), float(t[crest]), float(h[crest])
    return float(t[first]), None, None


def report(runs, model_path, archive, output):
    names = {"Coarse": "test-0.055", "Corrected": "test-model",
             "Cost control": "test-0.053", "Fine": "test-0.03667"}
    cases = {k: dict(np.load(runs / (v + ".npz"))) for k, v in names.items()}
    base = cases["Coarse"]
    model = read_model(model_path)
    t = base["time"]
    if any(not np.array_equal(c["time"], t) or not np.array_equal(c["probes"], base["probes"])
           or c["height"] != .55 for c in cases.values()) or .55 in model["training_heights"]:
        raise ValueError("Unaligned evaluation probes, times or train/test split")
    exp = observations(archive)
    # First measurement is ~22 microseconds after release. Use the first value at t=0.
    if t[-1] > exp[-1, 0]:
        raise ValueError("Simulation extends past the experimental recording")
    reference = np.column_stack([np.interp(t, exp[:, 0], col) for col in exp[:, 1:].T])
    series = {name: v["water_level"] for name, v in cases.items()}
    # Matched-pair ablation: replay the model on exactly the coarse trajectory.
    series["Corrected"] = predict(base["features"], model)
    output.mkdir(exist_ok=True, parents=True)
    summary = {}
    csv_cols = [t]
    header = ["time_s"]
    for name, y in series.items():
        if not np.isfinite(y).all():
            raise ValueError(f"Non-finite levels in {name}")
        case = cases[name]
        error = y - reference
        arrival, peak_t, peak_h = events(t, y[:, 0])
        summary[name] = dict(seconds=float(case["seconds"]), fluid_particles=int(case["nwater"]),
                             model_seconds=float(case["model_seconds"]), backend=str(case["backend"]),
                             spacing_m=float(case["spacing"]), steps=int(case["steps"]),
                             h2_rmse_m=float(np.mean(error[:, 0]**2)**.5),
                             h4_rmse_m=float(np.mean(error[:, 1]**2)**.5),
                             pooled_rmse_m=float(np.mean(error**2)**.5), h2_arrival_s=arrival,
                             h2_first_peak_s=peak_t, h2_first_peak_m=peak_h)
        csv_cols.extend(y.T)
        header.extend(f"{name.lower().replace(' ', '_')}_{g}_m" for g in ("h2", "h4"))
    a, pt, ph = events(t, reference[:, 0])
    summary["Experiment"] = dict(h2_arrival_s=a, h2_first_peak_s=pt, h2_first_peak_m=ph)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    with (output / "simulated.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(np.column_stack(csv_cols).round(7))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#263d4a", "text.color": "#203746", "savefig.dpi": 145})
    fig, axes = plt.subplots(2, 1, figsize=(8.1, 5.1), sharex=True, layout="constrained")
    for j, (ax, title) in enumerate(zip(axes, ("H2   |   Downstream of the gate", "H4   |   Reservoir"))):
        for name in ("Experiment", "Fine", "Coarse", "Corrected"):
            y = reference if name == "Experiment" else series[name]
            ax.plot(t, y[:, j], label=name, color=COLORS[name], lw=2 if name=="Corrected" else 1.4,
                    linestyle="--" if name=="Coarse" else "-")
        ax.set(title=title, ylabel="Water level (m)", xlim=(t[0], t[-1]), ylim=(0, None))
        ax.grid(axis="y", alpha=.18)
    axes[0].legend(ncol=4, frameon=False, fontsize=9)
    axes[-1].set_xlabel("Time after gate release (s)")
    fig.savefig(output / "water-level.png")
    plt.close(fig)

    # Keep replicate identity for paired comparisons; one warm-cache timing per method per run.
    rows = []
    for run_id, folder in enumerate([runs] + sorted(runs.glob("rep[0-9]*")), 1):
        raw = dict(np.load(folder / "test-0.055.npz"))
        for name, filename in names.items():
            result = dict(np.load(folder / (filename + ".npz")))
            if not np.array_equal(result["time"], t) or not np.array_equal(result["probes"], base["probes"]):
                raise ValueError("Mismatched repeat")
            y = predict(raw["features"], model) if name == "Corrected" else result["water_level"]
            delta = y - reference
            rmse = np.sqrt((delta**2).mean(axis=0))
            rows.append(dict(run=run_id, method=name, seconds=float(result["seconds"]),
                             h2_cm=100*rmse[0], h4_cm=100*rmse[1],
                             pooled_cm=100*np.sqrt((delta**2).mean())))
    with (output / "repeats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.8, 3.7), layout="constrained")
    for i, name in enumerate(names):
        group = [r for r in rows if r["method"] == name]
        seconds = [r["seconds"] for r in group]
        errors = [r["pooled_cm"] for r in group]
        marker = ["o", "D", "s", "^"][i]
        ax.scatter(seconds, errors, color=COLORS[name], s=30, alpha=.40, marker=marker)
        ax.scatter(np.median(seconds), np.median(errors), color=COLORS[name],
                   s=90, marker=marker, label=name)
    ax.grid(alpha=.2)
    ax.set(xlabel="Compute-to-output wall time (s)", ylabel="Pooled H2 / H4 RMSE (cm)",
           title="Two seconds of physical time   |   Small points show individual runs")
    ax.legend(ncol=2, frameon=False)
    fig.savefig(output / "error-time.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--archive", type=Path, help="Optional local SPHERIC_Test2.zip")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report(a.runs, a.model, a.archive, a.out)


if __name__ == "__main__":
    main()
