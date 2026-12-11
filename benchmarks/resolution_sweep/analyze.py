"""Score every sweep run against the SPHERIC Test 02 experiment and against each other."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import xlrd

GAUGES = ["H1", "H2", "H3", "H4"]
SENSORS = [f"P{i}" for i in range(1, 9)]


def experiment(archive):
    with ZipFile(archive) as z:
        sheet = xlrd.open_workbook(file_contents=z.read("test_case_2_exp_data.xls")).sheet_by_name("Experimental_data")
    labels = sheet.row_values(0)
    col = lambda name: np.array(sheet.col_values(labels.index(name), 1), float)
    return col("Time (s)"), {k: col(f"{k} (m)") for k in GAUGES}, {k: col(f"{k} (Pa)") for k in SENSORS}


def smooth(y, n):
    if n <= 1:
        return y
    k = np.ones(n) / n
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def arrival(t, h, level=0.02):
    hit = np.flatnonzero((h[:-1] >= level) & (h[1:] >= level))
    return float(t[hit[0]]) if len(hit) else None


def load(path):
    d = np.load(path)
    return dict(meta=json.loads(str(d["meta"])), ht=d["height_t"], h=d["heights"],
                pt=d["pressure_t"], p=d["pressure"])


def score(run, te, he, pe, window_ms):
    m = run["meta"]
    out = dict(m)
    end = m["simulated_s"]
    for i, g in enumerate(GAUGES):
        t = run["ht"]
        sim = run["h"][:, i]
        exp = np.interp(t, te, he[g])
        ok = np.isfinite(sim)
        out[f"{g}_rmse_m"] = float(np.sqrt(np.mean((sim[ok] - exp[ok]) ** 2)))
    out["H2_arrival_s"] = arrival(run["ht"], run["h"][:, 1])
    t = run["pt"]
    for i, s in enumerate(SENSORS):
        sim = smooth(run["p"][:, i], window_ms)
        exp = np.interp(t, te, smooth(pe[s], window_ms))
        out[f"{s}_rmse_pa"] = float(np.sqrt(np.mean((sim - exp) ** 2)))
    impact = (t >= 0.3) & (t <= 0.8)
    p1 = smooth(run["p"][:, 0], window_ms)
    if impact.any():
        k = np.argmax(np.where(impact, p1, -np.inf))
        out["P1_peak_pa"], out["P1_peak_s"] = float(p1[k]), float(t[k])
    late = (t >= 0.8) & (t <= end)
    out["P1_mean_0.8-2s_pa"] = float(p1[late].mean()) if late.any() else None
    out["pooled_H_rmse_m"] = float(np.sqrt(np.mean([out[f"{g}_rmse_m"] ** 2 for g in ("H2", "H4")])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--window-ms", type=int, default=10, help="Moving-average window for pressure (both series)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    te, he, pe = experiment(a.archive)
    rows, runs = [], {}
    for f in sorted(a.runs.glob("*.npz"), key=lambda f: (f.stem.split("-")[0], int(f.stem.split("-")[1]))):
        run = load(f)
        runs[f.stem] = run
        rows.append(score(run, te, he, pe, a.window_ms))
    # Self-convergence: RMS gap to the finest completed run of the same variant over the common interval.
    for variant in ("asis", "fixed", "fast", "dfsph"):
        mine = [r for r in rows if r["variant"] == variant and r["status"] == "ok"]
        if not mine:
            continue
        finest = max(mine, key=lambda r: r["layers"])
        ref = runs[f"{variant}-{finest['layers']}"]
        for r in rows:
            if r["variant"] != variant:
                continue
            run = runs[f"{variant}-{r['layers']}"]
            n = min(len(run["h"]), len(ref["h"]))
            gap = run["h"][:n, [1, 3]] - ref["h"][:n, [1, 3]]
            r["gap_to_finest_H2H4_m"] = float(np.sqrt(np.nanmean(gap ** 2)))
            n = min(len(run["p"]), len(ref["p"]))
            gp = smooth(run["p"][:n, 0], a.window_ms) - smooth(ref["p"][:n, 0], a.window_ms)
            r["gap_to_finest_P1_pa"] = float(np.sqrt(np.mean(gp ** 2)))
    impact = (te >= 0.3) & (te <= 0.8)
    p1 = smooth(pe["P1"], a.window_ms)
    k = np.argmax(np.where(impact, p1, -np.inf))
    exp_summary = dict(P1_peak_pa=float(p1[k]), P1_peak_s=float(te[k]),
                       H2_arrival_s=arrival(te, he["H2"]),
                       P1_mean_late_pa=float(p1[(te >= 0.8) & (te <= 2)].mean()))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(dict(experiment=exp_summary, runs=rows), indent=1))
    cols = ["variant", "layers", "spacing_m", "fluid_particles", "solid_particles", "steps", "wall_s", "status",
            "H1_rmse_m", "H2_rmse_m", "H3_rmse_m", "H4_rmse_m", "pooled_H_rmse_m", "H2_arrival_s",
            "P1_rmse_pa", "P3_rmse_pa", "P5_rmse_pa", "P7_rmse_pa", "P1_peak_pa", "P1_peak_s",
            "P1_mean_0.8-2s_pa", "gap_to_finest_H2H4_m", "gap_to_finest_P1_pa"]
    lines = [",".join(cols)] + [",".join(str(r.get(c, "")) for c in cols) for r in rows]
    (a.out / "summary.csv").write_text("\n".join(lines) + "\n")
    print(json.dumps(exp_summary))
    for r in rows:
        print(f"{r['variant']:5s} N={r['layers']:3d} n={r['fluid_particles']:>9,d} {r['wall_s']:7.0f}s "
              f"H2={r['H2_rmse_m']*100:5.2f}cm H4={r['H4_rmse_m']*100:5.2f}cm "
              f"P1={r['P1_rmse_pa']:6.0f}Pa P3={r['P3_rmse_pa']:6.0f}Pa peakP1={r.get('P1_peak_pa', 0):6.0f}@{r.get('P1_peak_s', 0):.3f} "
              f"arr={r['H2_arrival_s']} {r['status']}")
    try:
        plot(runs, te, he, pe, a.window_ms, a.out)
    except ImportError:
        pass


def plot(runs, te, he, pe, window, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for variant in ("asis", "fixed", "fast", "dfsph"):
        mine = sorted((r for k, r in runs.items() if k.startswith(variant)), key=lambda r: r["meta"]["layers"])
        if not mine:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
        cmap = plt.get_cmap("viridis")
        targets = [("H2", 1, "h"), ("H4", 3, "h"), ("P1", 0, "p"), ("P3", 2, "p")]
        for ax, (name, i, kind) in zip(axes.flat, targets):
            if kind == "h":
                ax.plot(te, he[name], color="black", lw=2, label="experiment")
                ax.set_ylabel(f"{name} water level (m)")
            else:
                ax.plot(te, smooth(pe[name], window), color="black", lw=2, label="experiment")
                ax.set_ylabel(f"{name} pressure (Pa)")
            for j, r in enumerate(mine):
                c = cmap(j / max(1, len(mine) - 1))
                if kind == "h":
                    ax.plot(r["ht"], r["h"][:, i], color=c, lw=1, label=f"N={r['meta']['layers']}")
                else:
                    ax.plot(r["pt"], smooth(r["p"][:, i], window), color=c, lw=1, label=f"N={r['meta']['layers']}")
            ax.set_xlim(0, 2)
            ax.set_xlabel("time (s)")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"WCSPH {variant}: SPHERIC Test 02, N = particles across 0.55 m")
        fig.savefig(out / f"{variant}-timeseries.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
