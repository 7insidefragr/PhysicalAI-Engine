"""Audit of the DFSPH obstacle-force label, without changing the solver.

The saved label (``FastTank.obstacle_force``) is sum_i V_i V_j p_i grad W over fluid i and
obstacle j, with p_i = rho0 * ksum_i taken once per millisecond, after the last substep. ksum only
collects the density solve (the divergence solve's kappas are never added) and it includes the
kappa of the final convergence check, which is computed but never applied to the fluid.

AuditTank re-runs a case and, at every pressure iteration that is really applied, adds the impulse
that the kick passes from fluid to each solid (reaction of the solid term in _kick_task), split by
solve (divergence / density) and by solid (obstacle / tank walls). It also tracks total fluid
momentum, the momentum the wall clamp adds, and the moment of the obstacle impulse about a fixed
point. The trajectory is the same as the original run (the audit only reads), which is checked by
recomputing the old label and comparing it to the stored one.

    python force_audit_sph.py --data ../../.temp/datasets/dambreak-v2 --ids 118,108,100 --out audit.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build(case):
    from physicalai_engine.fast_sph import FastTank, L, RHO0

    @ti.data_oriented
    class AuditTank(FastTank):
        def __init__(self, *a, moment_origin=(0.0, 0.0, 0.0), **k):
            super().__init__(*a, **k)
            self.imp = ti.Vector.field(3, ti.f64, shape=4)     # obstacle div, obstacle dens, walls div, walls dens
            self.mom_o = ti.Vector.field(3, ti.f64, shape=2)   # moment of obstacle impulse: div, dens
            self.mom = ti.Vector.field(3, ti.f64, shape=())
            self.o = ti.Vector(list(moment_origin))
            self.audit_on = True

        @ti.kernel
        def _boundary_impulse(self, dt: ti.f32, slot: ti.i32):
            for i in range(self.n):
                if self.material[i] == 1:
                    xi = self.x[i]
                    c = self.coord(xi)
                    for dx, dy, dz in ti.static(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
                        cx, cy, cz = c[0] + dx, c[1] + dy, c[2] + dz
                        if 0 <= cx < self.grid[0] and 0 <= cy < self.grid[1] and 0 <= cz < self.grid[2]:
                            a = self.lin(cx, cy, cz)
                            start = 0
                            if a > 0:
                                start = self.end[a - 1]
                            for j in range(start, self.end[a]):
                                if self.material[j] != 1:
                                    r = xi - self.x[j]
                                    rn = r.norm()
                                    if rn < self.support_radius:
                                        f = RHO0 * self.m_V[i] * self.m_V[j] * self.kappa[i] * dt * self.grad_w(r, rn)
                                        fd = ti.cast(f, ti.f64)
                                        if self.material[j] == 2:
                                            self.imp[slot] += fd
                                            arm = ti.cast(self.x[j], ti.f64) - ti.cast(self.o, ti.f64)
                                            self.mom_o[slot] += arm.cross(fd)
                                        else:
                                            self.imp[slot + 2] += fd

        @ti.kernel
        def _fluid_momentum(self):
            self.mom[None] = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
            for i in range(self.n):
                if self.material[i] == 1:
                    self.mom[None] += ti.cast(RHO0 * self.m_V[i] * self.v[i], ti.f64)

        def fluid_momentum(self):
            self._fluid_momentum()
            return self.mom[None].to_numpy()

        # Same control flow as FastTank._solve / df_step, plus the audit calls.
        def _solve(self, error, tol, min_iter, dt, slot):
            from physicalai_engine.fast_sph import ERR_SCALE
            it = 0
            while it < self.max_iter:
                error(dt)
                avg = self.err_acc[None] / ERR_SCALE / self.nwater
                if it >= min_iter and avg <= tol:
                    break
                self._df_kick_acc()
                self._boundary_impulse(dt, slot)
                self._df_apply(dt)
                it += 1
            self.iterations[slot] += it
            return it

        def df_step(self, dt):
            self.sort()
            self._df_density_factor()
            self._solve(self._df_divergence_error, self.divergence_tol, 1, dt, 0)
            self._df_density_for_viscosity()
            self._df_nonpressure()
            self._df_density_back()
            self._df_apply(dt)
            self._solve(self._df_density_error, self.density_tol, 2, dt, 1)
            self._df_pressure()
            self._df_drift(dt)
            before = self.fluid_momentum()
            self._wall_clamp()
            self.clamp += self.fluid_momentum() - before

    lo = (case["obs_x"] - case["obs_lx"] / 2, case["obs_y"] - case["obs_ly"] / 2, 0.0)
    hi = (case["obs_x"] + case["obs_lx"] / 2, case["obs_y"] + case["obs_ly"] / 2, case["obs_h"])
    tank = AuditTank(case.get("spacing", 0.0125), case["depth"], scheme="dfsph", water_x0=L - case["length"],
                     obstacle=(lo, hi), seed=case.get("seed", case["id"]),
                     obstacle_shape=case.get("shape", "box"), obstacle_geom=case.get("geom"),
                     moment_origin=(case["obs_x"], case["obs_y"], 0.0))
    tank.clamp = np.zeros(3)
    return tank


def audit_case(case, nms):
    t0 = time.perf_counter()
    tank = build(case)
    mass = float(1000.0 * tank.volume * tank.nwater)
    rows = dict(label=[], obst_div=[], obst_dens=[], wall_div=[], wall_dens=[], moment_div=[], moment_dens=[],
                dmom=[], clamp=[], gravity=[], substeps=[])
    p_prev = tank.fluid_momentum()
    for ms in range(1, nms + 1):
        tank.imp.fill(0.0); tank.mom_o.fill(0.0); tank.clamp[:] = 0.0
        k = tank.advance_ms()
        imp = tank.imp.to_numpy(); mo = tank.mom_o.to_numpy()
        p_now = tank.fluid_momentum()
        rows["label"].append(tank.obstacle_force())
        rows["obst_div"].append(imp[0] / 1e-3); rows["obst_dens"].append(imp[1] / 1e-3)
        rows["wall_div"].append(imp[2] / 1e-3); rows["wall_dens"].append(imp[3] / 1e-3)
        rows["moment_div"].append(mo[0] / 1e-3); rows["moment_dens"].append(mo[1] / 1e-3)
        rows["dmom"].append((p_now - p_prev) / 1e-3); rows["clamp"].append(tank.clamp.copy() / 1e-3)
        rows["gravity"].append(np.array([0.0, 0.0, -9.81 * mass])); rows["substeps"].append(k)
        p_prev = p_now
    out = {k: np.array(v) for k, v in rows.items()}
    out["wall_s"] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--ms", type=int, default=2000)
    ap.add_argument("--spacing", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, device_memory_fraction=0.85)
    cases = {c["id"]: c for c in json.loads((a.data / "cases.json").read_text())["cases"]}
    result = {}
    for cid in [int(x) for x in a.ids.split(",")]:
        case = dict(cases[cid])
        stored = np.load(a.data / f"case-{cid:04d}.npz")
        case["spacing"] = a.spacing or json.loads(str(stored["meta"]))["spacing_m"]
        r = audit_case(case, a.ms)
        ref = stored["force"][1:a.ms + 1]
        r["stored_label"] = ref
        same = float(np.abs(r["label"] - ref).max() / max(np.abs(ref).max(), 1e-9))
        print(json.dumps(dict(id=cid, wall_s=round(r["wall_s"]), trajectory_check_rel_max=same)), flush=True)
        for k, v in r.items():
            result[f"{cid}/{k}"] = v
        np.savez_compressed(a.out, **result)


if __name__ == "__main__":
    main()
