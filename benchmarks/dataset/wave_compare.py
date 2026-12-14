"""Wave-by-wave force comparison across solver settings.

Events are found once per base case, on the reference run (finest spacing, default clamp): local
maxima of the 20 ms frame force |Fx| above 25 % of the largest, at least 250 ms apart. Every run of
that base case is then scored in the same windows (event time +-100 ms): frame peak |Fx|, its time,
impulse Fx (from the 1 ms record), and frame peak |My| (moment about the obstacle base centre).

    python wave_compare.py --data ../../.temp/datasets/force-v2-check ../../.temp/datasets/force-v2-pad0 --ids 108,118,3013
"""
import argparse
import json
from pathlib import Path

import numpy as np


def frame(f):
    return np.array([f[max(0, 20 * k - 10):20 * k + 11].mean(0) for k in range(101)])


def runs(folders, ids):
    out = []
    for folder in folders:
        for path in sorted(Path(folder).glob("case-*.npz")):
            d = np.load(path)
            p, m = json.loads(str(d["params"])), json.loads(str(d["meta"]))
            if p.get("base_id") not in ids:
                continue
            out.append(dict(base=p["base_id"], spacing=m["spacing_m"], cfl=m["cfl"],
                            clamp=m.get("clamp_pad", 0.5 * m["spacing_m"]), clamp_label="wall" if p.get("clamp_pad") == 0.0 else "s/2",
                            force=d["force"].astype(float),
                            my=np.r_[np.zeros((1, 3)), d["moment"][:, :2].astype(float).sum(1) / 1e-3]))
    return out


def events(fx):
    fr = np.abs(frame(fx)[:, 0])
    fr[:6] = 0
    peaks = [k for k in range(1, 100) if fr[k] >= fr[k - 1] and fr[k] >= fr[k + 1] and fr[k] > 0.25 * fr.max()]
    peaks.sort(key=lambda k: -fr[k])
    keep = []
    for k in peaks:
        if all(abs(k - j) * 20 >= 250 for j in keep):
            keep.append(k)
    return sorted(keep)


def score(r, k):
    lo, hi = max(0, 20 * k - 100), min(2000, 20 * k + 100)
    frx = frame(r["force"])[:, 0]
    frm = frame(r["my"])[:, 1]
    ks = range(max(lo // 20, 6), hi // 20 + 1)
    kk = max(ks, key=lambda j: abs(frx[j]))
    return dict(peak=abs(frx[kk]), t=kk * 20, impulse=r["force"][lo + 1:hi + 1, 0].sum() * 1e-3,
                my=max(abs(frm[j]) for j in ks))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--ids", required=True)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    rs = runs(a.data, ids)
    table = []
    for base in ids:
        group = [r for r in rs if r["base"] == base]
        ref = min((r for r in group if r["clamp_label"] == "s/2"), key=lambda r: (r["spacing"], -r["cfl"]))
        ev = events(ref["force"])
        print(f"--- case {base}: events at {[k * 20 for k in ev]} ms")
        for r in sorted(group, key=lambda r: (r["clamp_label"], -r["spacing"], -r["cfl"])):
            sc = [score(r, k) for k in ev]
            row = dict(base=base, clamp=r["clamp_label"], spacing=r["spacing"], cfl=r["cfl"],
                       waves=[{k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()} for s in sc])
            table.append(row)
            print(json.dumps(dict(clamp=row["clamp"], spacing=row["spacing"], cfl=row["cfl"],
                                  peak=[w["peak"] for w in row["waves"]], t=[w["t"] for w in row["waves"]],
                                  impulse=[w["impulse"] for w in row["waves"]], my=[w["my"] for w in row["waves"]])))
    # Spread per setting family: max/min over the four resolution / time-step runs.
    print("--- spread (max/min - 1) over the 4 resolution/time-step runs")
    for base in ids:
        for clamp in ("s/2", "wall"):
            rows = [t for t in table if t["base"] == base and t["clamp"] == clamp]
            if len(rows) < 2:
                continue
            nw = len(rows[0]["waves"])
            spread = lambda key, w: round(max(abs(r["waves"][w][key]) for r in rows) /
                                          max(min(abs(r["waves"][w][key]) for r in rows), 1e-9) - 1, 3)
            print(json.dumps(dict(base=base, clamp=clamp, peak=[spread("peak", w) for w in range(nw)],
                                  impulse=[spread("impulse", w) for w in range(nw)],
                                  my=[spread("my", w) for w in range(nw)])))


if __name__ == "__main__":
    main()
