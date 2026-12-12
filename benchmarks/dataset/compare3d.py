"""Compare the 2-D FNO, the 3-D FNO and Walrus (zero-shot and fine-tuned) on dambreak-v2.

All models are scored on the same frames (CONTEXT..100, i.e. 0.12-2.0 s) against the same DFSPH
runs. The 2-D FNO only predicts water depth, so it appears in the depth column only.

    python benchmarks/dataset/compare3d.py --data .temp/datasets/dambreak-v2 --models .temp/models --out .temp/models/compare3d
"""
import argparse
import json
from pathlib import Path

import numpy as np

from vol3d import CONTEXT, DZ, load, score

MODELS = {  # label: (prediction file pattern, kind)
    "FNO 2D (depth only)": ("fno-v1/pred-{split}.npz", "depth"),
    "FNO 3D": ("fno3d-v2/pred-{split}.npz", "volume"),
    "Walrus zero-shot": ("walrus-v2/pred-zero_shot-{split}.npz", "volume"),
    "Walrus fine-tuned, lr 3e-5": ("walrus-v2/pred-finetuned-{split}.npz", "volume"),
    "Walrus fine-tuned, lr 1e-4": ("walrus-v2-lr1e-4/pred-finetuned-{split}.npz", "volume"),
}


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    data = load(a.data)
    byid = {c[2]["id"]: c for split in data.values() for c in split}
    table, curves, preds = {}, {}, {}
    for label, (pattern, kind) in MODELS.items():
        for split in ("interp", "extrap"):
            f = a.models / pattern.format(split=split)
            if not f.exists():
                continue
            d = np.load(f)
            rows, curve = [], []
            for pred, cid in zip(d["pred"].astype(np.float32), d["ids"]):
                vol, depth, _ = byid[int(cid)]
                if kind == "depth":
                    pd = pred
                    rows.append(dict(depth=rel(pd[CONTEXT:], depth[CONTEXT:])))
                else:
                    pd = pred[:, 0].sum(-1) * DZ
                    rows.append(score(pred, vol, depth))
                curve.append(np.linalg.norm((pd - depth).reshape(len(depth), -1), axis=1)
                             / np.linalg.norm(depth.reshape(len(depth), -1), axis=1))
                preds[(label, int(cid))] = pd
            table[(label, split)] = dict(n=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
            curves[(label, split)] = np.mean(curve, 0)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "table.json").write_text(json.dumps({f"{m} | {s}": v for (m, s), v in table.items()}, indent=1))
    for (m, s), v in table.items():
        print(f"{m:22s} {s:7s} n={v['n']:2d} " + " ".join(f"{k}={v[k]:.3f}" for k in v if k != "n"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(101) * 0.02
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, split in zip(axes, ("interp", "extrap")):
        for (m, s), c in curves.items():
            if s == split:
                ax.plot(t[CONTEXT:], c[CONTEXT:], label=f"{m} (n={table[(m, s)]['n']})")
        ax.set_title(f"{split}: water-depth relative L2 error vs time")
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("relative L2")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / "error_vs_time.png", dpi=130)

    # Depth maps of one interpolation case, with every model that predicted it.
    interp_ids = [c[2]["id"] for c in data["interp"]]
    cid = next((c for c in interp_ids if sum((m, c) in preds for m in MODELS) >= 3), None)
    if cid is not None:
        labels = ["DFSPH"] + [m for m in MODELS if (m, cid) in preds]
        frames = [20, 50, 80]
        fig, axes = plt.subplots(len(labels), len(frames), figsize=(10, 1.15 * len(labels) + 0.6))
        vmax = byid[cid][1].max()
        for i, m in enumerate(labels):
            movie = byid[cid][1] if m == "DFSPH" else preds[(m, cid)]
            for j, k in enumerate(frames):
                ax = axes[i, j]
                ax.imshow(movie[k].T, origin="lower", vmin=0, vmax=vmax, cmap="Blues", aspect="auto")
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(f"t = {k * 0.02:.1f} s")
                if j == 0:
                    ax.set_ylabel(m, fontsize=8)
        fig.suptitle(f"water depth, case {cid}")
        fig.tight_layout()
        fig.savefig(a.out / f"depth_case{cid}.png", dpi=130)


if __name__ == "__main__":
    main()
