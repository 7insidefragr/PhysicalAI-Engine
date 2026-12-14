"""Case list for dataset force-v2: the existing dam-break cases rerun with the corrected force record.

* every distinct box case of dambreak-v2, active-r1, random-r1, strata-active-r2, strata-random-r2
  (duplicates across the sources are merged; all sources and their ids are kept in ``sources``)
* the 16 cylinder / wedge cases of geometry-v1 and one each of a U, an L, a holed plate and a pier
  group (geometry built by physicalai_engine.geometry)
* particle-order repeats (``seed`` changes the order only): 30 representative cases x 2 extra
  seeds, and 3 key cases (108, 118, 124 of dambreak-v2) x 4 extra seeds. A repeat keeps the split
  and the ``group`` of its base case, so repeats never straddle train and test.

All cases: spacing 0.01 m, cfl 0.4, wall clamp at the wall surface (clamp_pad = 0).

    python plan_force_v2.py --datasets ../../.temp/datasets --out ../../.temp/datasets/force-v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
KEYS = ("depth", "length", "obs_x", "obs_y", "obs_lx", "obs_ly", "obs_h")
BOX_SOURCES = ("dambreak-v2", "active-r1", "random-r1", "strata-active-r2", "strata-random-r2")
KEY_CASES = (108, 118, 124)


def kmeans_pick(x, k, rng, iters=50):
    """Indices of k cases, one nearest each k-means centre (normalised parameters)."""
    z = (x - x.min(0)) / np.maximum(x.max(0) - x.min(0), 1e-9)
    c = z[rng.choice(len(z), k, replace=False)]
    for _ in range(iters):
        lab = ((z[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.array([z[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    picked = []
    for j in range(k):
        order = ((z - c[j]) ** 2).sum(-1).argsort()
        picked.append(next(int(i) for i in order if int(i) not in picked))
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261214)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    merged = {}
    for src in BOX_SOURCES:
        for c in json.loads((a.datasets / src / "cases.json").read_text())["cases"]:
            key = tuple(round(c[k], 4) for k in KEYS)
            if key in merged:
                merged[key]["sources"].append(dict(source=src, id=c["id"], split=c["split"]))
                continue
            merged[key] = dict({k: c[k] for k in KEYS}, split=c["split"], shape="box",
                               seed=c.get("seed", c["id"]), sources=[dict(source=src, id=c["id"], split=c["split"])])
    base = list(merged.values())
    for c in base:  # a case that is a test case anywhere stays a test case
        splits = {s["split"] for s in c["sources"]}
        c["split"] = next((s for s in ("interp", "extrap") if s in splits), "train")

    geo = json.loads((a.datasets / "geometry-v1" / "cases.json").read_text())["cases"]
    for c in geo:
        if c.get("shape", "box") != "box":
            base.append(dict({k: c[k] for k in KEYS}, split="geometry", shape=c["shape"], seed=c.get("seed", c["id"]),
                             sources=[dict(source="geometry-v1", id=c["id"], split=c["split"])]))
    from physicalai_engine.geometry import bounds, random_obstacle
    for kind in ("u", "l", "holed", "piers"):
        while True:
            depth, length = rng.uniform(0.35, 0.65), rng.uniform(0.9, 1.4)
            x, y, h = rng.uniform(0.6, 1.2), rng.uniform(0.35, 0.65), rng.uniform(0.12, 0.28)
            g = random_obstacle(kind, rng, float(x), float(y), float(h))
            lo, hi = bounds(g)
            if lo[1] > 0.04 and hi[1] < 0.96 and lo[0] > 0.1 and hi[0] < 3.22 - length - 0.2:
                break
        g = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()} for p in g]
        base.append(dict(depth=round(depth, 4), length=round(length, 4), obs_x=round((lo[0] + hi[0]) / 2, 4),
                         obs_y=round((lo[1] + hi[1]) / 2, 4), obs_lx=round(hi[0] - lo[0], 4),
                         obs_ly=round(hi[1] - lo[1], 4), obs_h=round(hi[2], 4), split="geometry", shape=kind,
                         geom=g, seed=int(rng.integers(1, 10 ** 6)), sources=[]))

    for i, c in enumerate(base):
        c.update(id=i, group=i, repeat=0, spacing=0.01, cfl=0.4, clamp_pad=0.0)

    key_idx = [next(i for i, c in enumerate(base) if any(s["source"] == "dambreak-v2" and s["id"] == k
                                                         for s in c["sources"])) for k in KEY_CASES]
    pool = [i for i in range(len(base)) if i not in key_idx and base[i]["shape"] in ("box", "cylinder", "wedge")]
    x = np.array([[base[i][k] for k in KEYS] + [base[i]["shape"] != "box"] for i in pool], float)
    reps = [pool[j] for j in kmeans_pick(x, 30, rng)]

    cases = list(base)
    nid = len(base)
    for i, extra in [(i, 2) for i in reps] + [(i, 4) for i in key_idx]:
        for r in range(1, extra + 1):
            c = dict(base[i], id=nid, repeat=r, seed=base[i]["seed"] * 100 + r)
            cases.append(c)
            nid += 1
    a.out.mkdir(parents=True, exist_ok=True)
    summary = dict(distinct=len(base), box=sum(c["shape"] == "box" for c in base),
                   non_box=sum(c["shape"] != "box" for c in base), repeats=len(cases) - len(base),
                   total=len(cases), representative=[base[i]["id"] for i in reps], key=[base[i]["id"] for i in key_idx])
    (a.out / "cases.json").write_text(json.dumps(dict(note=__doc__, summary=summary, cases=cases), indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
