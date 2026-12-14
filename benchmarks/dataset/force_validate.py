"""Checks of the DFSPH force record (physicalai_engine.fast_sph recording + generate.py outputs).

    python force_validate.py identity --data ../../.temp/datasets/geometry-v1 --id 3013 --ms 300
        the run with recording on has bit-identical positions and velocities to the run without
    python force_validate.py report --data ../../.temp/datasets/force-v2-check
        still-water and convergence tables from cases generated with generate.py run
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
G, RHO0 = 9.81, 1000.0


def identity(a):
    import taichi as ti
    from physicalai_engine.fast_sph import FastTank, L
    case = {c["id"]: c for c in json.loads((a.data / "cases.json").read_text())["cases"]}[a.id]
    spacing = json.loads(str(np.load(a.data / f"case-{a.id:04d}.npz")["meta"]))["spacing_m"]
    states = []
    for record in (False, True):
        ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, device_memory_fraction=0.85)
        lo = (case["obs_x"] - case["obs_lx"] / 2, case["obs_y"] - case["obs_ly"] / 2, 0.0)
        hi = (case["obs_x"] + case["obs_lx"] / 2, case["obs_y"] + case["obs_ly"] / 2, case["obs_h"])
        t = FastTank(spacing, case["depth"], scheme="dfsph", water_x0=L - case["length"], obstacle=(lo, hi),
                     seed=case.get("seed", case["id"]), obstacle_shape=case.get("shape", "box"))
        if record:
            t.start_recording()
        for _ in range(a.ms):
            t.advance_ms()
        order = np.argsort(t.pid.to_numpy())
        states.append((t.x.to_numpy()[order], t.v.to_numpy()[order], t.steps))
        ti.reset()
    (x0, v0, s0), (x1, v1, s1) = states
    print(json.dumps(dict(id=a.id, ms=a.ms, steps=[s0, s1], positions_identical=bool(np.array_equal(x0, x1)),
                          velocities_identical=bool(np.array_equal(v0, v1)),
                          max_abs_dx=float(np.abs(x0 - x1).max()))))


def load(path):
    d = np.load(path)
    return d, json.loads(str(d["params"])), json.loads(str(d["meta"]))


def still(d, p, m, t0=1000):
    """Hydrostatics over t >= t0 ms: obstacle force and zone pressures vs rho g (H - z)."""
    imp = d["impulse"][t0:].astype(float)
    total = imp.sum(1).mean(0) / 1e-3                     # all solids, N
    mass = None
    obst = imp[:, :2].sum(1).mean(0) / 1e-3
    zi = d["zone_impulse"][t0:].astype(float).mean(0) / 1e-3
    za, zn, zc = d["zone_area"], d["zone_normal"], d["zone_centroid"]
    fa = d["face_area"]
    fz = d["face_normal_impulse"][t0:].astype(float).mean(0) / 1e-3
    zc_band = (np.arange(24) % 4 + 0.5) / 4 * p["obs_h"]
    rows = []
    for z in np.nonzero(fa > 0)[0]:
        p_sim = fz[z] / fa[z]
        zc[z][2] = zc_band[z] if z // 4 < 4 else p["obs_h"]
        p_hyd = RHO0 * G * max(p["depth"] - zc[z][2], 0.0)
        rows.append(dict(zone=int(z), z=round(float(zc[z][2]), 3), area=round(float(fa[z]), 4),
                         p_sim=round(float(p_sim), 1), p_hydro=round(p_hyd, 1)))
    top = [r for r in rows if r["zone"] // 4 == 4]
    a_top = sum(r["area"] for r in top)
    return dict(id=p["id"], solids_Fz_N=round(float(total[2]), 1), obstacle_F_N=[round(float(x), 1) for x in obst],
                obstacle_Fz_hydro_N=round(-RHO0 * G * (p["depth"] - p["obs_h"]) * a_top, 1), zones=rows,
                budget=m["budget_residual_mean_abs"])


def events(f, dt=1e-3):
    return dict(peak=float(np.abs(f).max()), t_peak_ms=int(np.abs(f).argmax() * dt * 1000))


def frame(f):
    """+-10 ms average around every 20 ms frame, as force3d.frame_force (frames 6..100)."""
    out = [f[max(0, 20 * k - 10):20 * k + 11].mean(0) for k in range(101)]
    return np.array(out)[6:]


def summarise(d):
    f = d["force"].astype(float)
    imp = d["impulse"].astype(float)
    mom = d["moment"].astype(float)
    fr = frame(f)
    s = slice(120, None)
    sm10 = np.apply_along_axis(lambda x: np.convolve(x, np.ones(10) / 10, "same"), 0, f)
    return dict(peak_1ms=float(np.abs(f[s, 0]).max()), peak_10ms=float(np.abs(sm10[s, 0]).max()),
                peak_frame=float(np.abs(fr[:, 0]).max()), t_peak_frame_ms=int((np.abs(fr[:, 0]).argmax() + 6) * 20),
                impulse_x=float(imp[119:, :2, 0].sum()), my_peak_frame=float(np.abs(frame(
                    np.r_[np.zeros((1, 3)), mom[:, :2].sum(1) / 1e-3])[:, 1]).max()),
                legacy_over_new_impulse=float(d["force_legacy"][120:, 0].sum() / f[120:, 0].sum()))


def report(a):
    out = {}
    for path in sorted(a.data.glob("case-*.npz")):
        d, p, m = load(path)
        if p["split"] == "still":
            out[path.stem] = still(d, p, m)
        else:
            out[path.stem] = dict(base=p.get("base_id"), spacing=m["spacing_m"], cfl=m["cfl"],
                                  budget=m["budget_residual_mean_abs"], deep=m["deep_impulse_share"],
                                  depth=d["heightmap"].astype(float), **summarise(d))
    (a.data / "report.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "depth"}
                                                    for k, v in out.items()}, indent=1))
    # Convergence: against the finest spacing of each base case.
    by = {}
    for k, v in out.items():
        if "base" in v and v["base"] is not None:
            by.setdefault(v["base"], []).append(v)
    for base, runs in sorted(by.items()):
        ref = min(runs, key=lambda r: (r["spacing"], r["cfl"]))
        print(f"--- case {base} (reference: spacing {ref['spacing']}, cfl {ref['cfl']})")
        for r in sorted(runs, key=lambda r: (-r["spacing"], -r["cfl"])):
            dh = np.linalg.norm(r["depth"][12:] - ref["depth"][12:]) / np.linalg.norm(ref["depth"][12:])
            print(json.dumps(dict(spacing=r["spacing"], cfl=r["cfl"], peak_frame=round(r["peak_frame"], 1),
                                  peak_10ms=round(r["peak_10ms"], 1), peak_1ms=round(r["peak_1ms"], 1),
                                  t_peak=r["t_peak_frame_ms"], impulse_x=round(r["impulse_x"], 2),
                                  my_peak=round(r["my_peak_frame"], 1), depth_diff_vs_ref=round(float(dh), 4),
                                  legacy_over_new=round(r["legacy_over_new_impulse"], 3),
                                  budget=[float(f"{x:.3g}") for x in r["budget"]], deep=round(r["deep"], 4))))
    for k, v in out.items():
        if "zones" in v:
            print("--- still", json.dumps({kk: vv for kk, vv in v.items() if kk != "zones"}))
            for z in v["zones"]:
                print("   ", json.dumps(z))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("identity")
    i.add_argument("--data", type=Path, required=True)
    i.add_argument("--id", type=int, required=True)
    i.add_argument("--ms", type=int, default=300)
    r = sub.add_parser("report")
    r.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    identity(a) if a.cmd == "identity" else report(a)


if __name__ == "__main__":
    main()
