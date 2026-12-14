"""Why does the wall clamp carry about half the water's weight? Controlled still-water runs.

The tank is filled to ``depth`` with no obstacle in the water (FastTank needs one, so a few
particles sit above the free surface). Variants change only the wall clamp or the solver
tolerance; the solver itself is untouched (the clamp is overridden in a subclass).

    clamp=half   clamp at s/2 from the wall surface (the solver's default)
    clamp=quarter, clamp=zero   the same at s/4 and at the wall surface itself
    clamp=off    no clamp (penetration is monitored)
    tol=...      density tolerance (default 5e-4)

Per millisecond: vertical support by pressure on the walls (applied impulse / 1 ms), by the clamp,
the water's weight, fluid vertical momentum change; also the lowest particle and how many
particles are below the floor's surface (z < 0) or below the floor's first particle layer.

    python boundary_study.py --variants half,zero,off --depth 0.4 --ms 2000 --out study.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def make(variant, depth, spacing, tol):
    from physicalai_engine.fast_sph import FastTank, L, W

    @ti.data_oriented
    class StudyTank(FastTank):
        def __init__(self, *a, clamp="half", **k):
            super().__init__(*a, **k)
            self.clamp_mode = clamp
            self.pad = ti.field(ti.f32, shape=())
            self.pad[None] = dict(half=0.5, quarter=0.25, zero=0.0, off=0.0)[clamp] * self.particle_diameter
            self.stat = ti.field(ti.f32, shape=4)

        @ti.kernel
        def _clamp(self):
            pad = self.pad[None]
            for i in range(self.n):
                if self.material[i] == 1:
                    for a in ti.static(range(3)):
                        if self.x[i][a] < pad:
                            self.x[i][a] = pad
                            self.v[i][a] = ti.max(self.v[i][a], 0.)
                        if ti.static(a < 2):
                            upper = ti.static((L, W)[a]) - pad
                            if self.x[i][a] > upper:
                                self.x[i][a] = upper
                                self.v[i][a] = ti.min(self.v[i][a], 0.)

        def _wall_clamp(self):
            if self.clamp_mode != "off":
                self._clamp()

        @ti.kernel
        def _stats(self):
            self.stat[0] = 1e9
            self.stat[1] = 0.0
            self.stat[2] = 0.0
            self.stat[3] = 0.0
            for i in range(self.n):
                if self.material[i] == 1:
                    z = self.x[i][2]
                    ti.atomic_min(self.stat[0], z)
                    if z < 0.0:
                        self.stat[1] += 1.0
                    if z < -0.5 * self.particle_diameter:
                        self.stat[2] += 1.0
                    if z < 1.5 * self.particle_diameter:
                        self.stat[3] += self.density[i]  # density ratio of the bottom layer (sum)

        def stats(self):
            self._stats()
            return self.stat.to_numpy()

    obstacle = ((0.05, 0.05, depth + 0.2), (0.09, 0.09, depth + 0.24))   # above the water, never wetted
    t = StudyTank(spacing, depth, scheme="dfsph", water_x0=0.0, obstacle=obstacle, seed=0, clamp=variant,
                  density_tol=tol)
    return t


def run(variant, depth, spacing, nms, tol):
    t0 = time.perf_counter()
    t = make(variant, depth, spacing, tol)
    mass = 1000.0 * t.volume * t.nwater
    weight = 9.81 * mass
    t.start_recording()
    rows = []
    p0 = t.fluid_momenta()[0]
    for ms in range(1, nms + 1):
        t.reset_record()
        t.advance_ms()
        r = t.read_record()
        p1 = t.fluid_momenta()[0]
        st = t.stats()
        rows.append(dict(walls_z=-r["imp"][2:, 2].sum() / 1e-3, obst_z=-r["imp"][:2, 2].sum() / 1e-3,
                         clamp_z=r["clamp"][0][2] / 1e-3, dpz=(p1 - p0)[2] / 1e-3, zmin=float(st[0]),
                         below_wall=int(st[1]), below_layer=int(st[2]),
                         iters_div=t.iterations[0], iters_dens=t.iterations[1], substeps=t.steps))
        p0 = p1
    arr = lambda k: np.array([r[k] for r in rows], float)
    late = slice(nms // 2, None)
    n_bottom = int((t.x.to_numpy()[:t.n][t.material.to_numpy() == 1][:, 2] < 1.5 * spacing).sum())
    out = dict(variant=variant, tol=tol, depth=depth, spacing=spacing, nwater=int(t.nwater), weight_N=weight,
               pressure_support=float(arr("walls_z")[late].mean() / weight),
               clamp_support=float(arr("clamp_z")[late].mean() / weight),
               momentum_change=float(arr("dpz")[late].mean() / weight),
               zmin_late=float(arr("zmin")[late].min()), below_wall_max=int(arr("below_wall").max()),
               below_layer_max=int(arr("below_layer").max()),
               bottom_layer_density=float(t.stats()[3] / max(n_bottom, 1)),
               iterations_per_substep=[(rows[-1]["iters_div"] - rows[nms // 2]["iters_div"]) /
                                       max(rows[-1]["substeps"] - rows[nms // 2]["substeps"], 1),
                                       (rows[-1]["iters_dens"] - rows[nms // 2]["iters_dens"]) /
                                       max(rows[-1]["substeps"] - rows[nms // 2]["substeps"], 1)],
               free_surface_m=float(np.percentile(t.x.to_numpy()[t.material.to_numpy() == 1][:, 2], 99.9)),
               wall_s=time.perf_counter() - t0,
               series=dict(pressure=arr("walls_z")[::10].round(1).tolist(), clamp=arr("clamp_z")[::10].round(1).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", required=True, help="comma list of clamp modes, each optionally :tol")
    ap.add_argument("--depth", type=float, default=0.4)
    ap.add_argument("--spacing", type=float, default=0.01)
    ap.add_argument("--ms", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, device_memory_fraction=0.85)
    results = json.loads(a.out.read_text()) if a.out.exists() else []
    for v in a.variants.split(","):
        mode, _, tol = v.partition(":")
        r = run(mode, a.depth, a.spacing, a.ms, float(tol) if tol else 5e-4)
        print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items() if k != "series"}),
              flush=True)
        results.append(r)
        a.out.write_text(json.dumps(results, indent=1))
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, device_memory_fraction=0.85)


if __name__ == "__main__":
    main()
