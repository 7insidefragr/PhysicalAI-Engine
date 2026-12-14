"""Generate a DFSPH dataset of dam breaks hitting a box obstacle.

    python benchmarks/dataset/generate.py plan --out data/dambreak-v1
    python benchmarks/dataset/generate.py run --out data/dambreak-v1 --shard 0 --shards 2   # CUDA_VISIBLE_DEVICES=0
    python benchmarks/dataset/generate.py run --out data/dambreak-v1 --shard 1 --shards 2   # CUDA_VISIBLE_DEVICES=1

The tank is the SPHERIC Test 02 tank (3.22 x 1 x 1 m, open roof). A water column fills
x in [3.22 - length, 3.22] up to ``depth``; one box sits on the floor upstream.

Splits
* train    - Latin hypercube over the training box below.
* interp   - a separate Latin hypercube over the same box (unseen, in range).
* extrap   - deeper water or a taller/wider obstacle than anything in train.

Per case (``case-XXXX.npz``):
* ``heightmap``  (T=201, 64, 20) float16  water volume per unit area (m) in 5.03 x 5 cm columns, every 10 ms
* ``force``      (2001, 3) float32       liquid pressure force on the obstacle (N), every 1 ms
* ``snapshots``  (41, K, 6) float16      positions and velocities of a fixed random subset of K liquid particles, every 50 ms
* ``volume``     (101, 4, 64, 20, 24) float16  3-D liquid volume fraction and velocity (u, v, w) in ~5 cm cells up to z = 1.2 m, every 20 ms
* ``params``, ``meta`` (JSON strings)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import taichi as ti

L, W = 3.22, 1.0
NX, NY = 64, 20
NZ, ZTOP = 24, 1.2  # 3-D volume grid: 64 x 20 x 24 cells of ~5 cm, up to z = 1.2 m
TRAIN = dict(depth=(0.30, 0.70), length=(0.80, 1.60), obs_x=(0.40, 1.30), obs_y=(0.25, 0.75),
             obs_lx=(0.10, 0.30), obs_ly=(0.15, 0.50), obs_h=(0.08, 0.30))
EXTRAP = dict(depth=(0.70, 0.80), obs_h=(0.30, 0.40), obs_ly=(0.50, 0.70))


def lhs(rng, n, box):
    keys = list(box)
    u = (np.stack([rng.permutation(n) for _ in keys], 1) + rng.random((n, len(keys)))) / n
    return [{k: box[k][0] + u[i, j] * (box[k][1] - box[k][0]) for j, k in enumerate(keys)} for i in range(n)]


def legal(p):
    p = dict(p)
    p["obs_y"] = min(max(p["obs_y"], p["obs_ly"] / 2 + 0.02), W - p["obs_ly"] / 2 - 0.02)
    # Keep at least 0.2 m of dry floor between the obstacle and the water column.
    p["obs_x"] = min(p["obs_x"], L - p["length"] - 0.2 - p["obs_lx"] / 2)
    return {k: round(float(v), 4) for k, v in p.items()}


def plan(out, n_train, n_interp, n_extrap, seed):
    rng = np.random.default_rng(seed)
    cases = [dict(split="train", **legal(p)) for p in lhs(rng, n_train, TRAIN)]
    cases += [dict(split="interp", **legal(p)) for p in lhs(rng, n_interp, TRAIN)]
    for i, p in enumerate(lhs(rng, n_extrap, TRAIN)):
        # Each extrapolation case leaves the training box along one or two axes.
        axes = [["depth"], ["obs_h"], ["obs_ly"], ["depth", "obs_h"]][i % 4]
        for k in axes:
            p[k] = EXTRAP[k][0] + rng.random() * (EXTRAP[k][1] - EXTRAP[k][0])
        cases.append(dict(split="extrap", extrap_axes=axes, **legal(p)))
    for i, c in enumerate(cases):
        c["id"] = i
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps(dict(train_box=TRAIN, extrap_box=EXTRAP, seed=seed,
                                                    cases=cases), indent=1))
    print(f"{len(cases)} cases -> {out / 'cases.json'}")


@ti.data_oriented
class Recorder:
    def __init__(self, tank, k):
        self.t = tank
        self.k = k
        self.hm = ti.field(ti.f32, shape=(NX, NY))
        self.snap = ti.Vector.field(6, ti.f32, shape=k)
        self.vol = ti.Vector.field(4, ti.f32, shape=(NX, NY, NZ))  # sum V, sum V*u, sum V*v, sum V*w

    @ti.kernel
    def volume(self):
        for a, b, c in self.vol:
            self.vol[a, b, c] = ti.Vector([0.0, 0.0, 0.0, 0.0])
        for i in range(self.t.n):
            if self.t.material[i] == 1:
                # Cloud-in-cell (trilinear) deposit: a 1 cm lattice binned into 5 cm cells aliases otherwise.
                p, v = self.t.x[i], self.t.v[i]
                g = ti.Vector([p[0] / (L / NX), p[1] / (W / NY), p[2] / (ZTOP / NZ)]) - 0.5
                base = ti.cast(ti.floor(g), ti.i32)
                f = g - base
                m = self.t.m_V[i]
                q = ti.Vector([m, m * v[0], m * v[1], m * v[2]])
                for da, db, dc in ti.static(ti.ndrange(2, 2, 2)):
                    w = (f[0] if da else 1 - f[0]) * (f[1] if db else 1 - f[1]) * (f[2] if dc else 1 - f[2])
                    a = ti.min(NX - 1, ti.max(0, base[0] + da))
                    b = ti.min(NY - 1, ti.max(0, base[1] + db))
                    c = ti.min(NZ - 1, ti.max(0, base[2] + dc))
                    self.vol[a, b, c] += w * q

    def volume_fields(self):
        """(4, NX, NY, NZ): liquid volume fraction and volume-averaged velocity (m/s)."""
        self.volume()
        s = self.vol.to_numpy()
        frac = s[..., 0] / ((L / NX) * (W / NY) * (ZTOP / NZ))
        vel = s[..., 1:] / np.maximum(s[..., :1], 1e-12)
        return np.concatenate([frac[None], np.moveaxis(vel, -1, 0)], 0)

    @ti.kernel
    def heightmap(self):
        for a, b in self.hm:
            self.hm[a, b] = 0.0
        for i in range(self.t.n):
            if self.t.material[i] == 1:
                p = self.t.x[i]
                a = ti.min(NX - 1, ti.max(0, ti.cast(p[0] / (L / NX), ti.i32)))
                b = ti.min(NY - 1, ti.max(0, ti.cast(p[1] / (W / NY), ti.i32)))
                self.hm[a, b] += self.t.m_V[i] / ((L / NX) * (W / NY))

    @ti.kernel
    def snapshot(self):
        for i in range(self.t.n):
            if self.t.material[i] == 1 and self.t.pid[i] < self.k:
                p, v = self.t.x[i], self.t.v[i]
                self.snap[self.t.pid[i]] = ti.Vector([p[0], p[1], p[2], v[0], v[1], v[2]])


def simulate(case, spacing, duration, k_snap, path):
    from physicalai_engine.fast_sph import FastTank
    started = time.perf_counter()
    lo = (case["obs_x"] - case["obs_lx"] / 2, case["obs_y"] - case["obs_ly"] / 2, 0.0)
    hi = (case["obs_x"] + case["obs_lx"] / 2, case["obs_y"] + case["obs_ly"] / 2, case["obs_h"])
    tank = FastTank(spacing, case["depth"], scheme="dfsph", water_x0=L - case["length"],
                    obstacle=(lo, hi), seed=case.get("seed", case["id"]),
                    obstacle_shape=case.get("shape", "box"))
    k = min(k_snap, tank.nwater)
    rec = Recorder(tank, k)
    nms = round(duration * 1000)
    hms, forces, snaps = [], [np.zeros(3, "f4")], []
    rec.heightmap(); hms.append(rec.hm.to_numpy())
    rec.snapshot(); snaps.append(rec.snap.to_numpy())
    vols = [rec.volume_fields()]
    status = "ok"
    for ms in range(1, nms + 1):
        tank.advance_ms()
        if ms == case.get("repermute_ms"):
            # Same physical state, new particle ids: only the order of the solver's sums changes
            # from here on. Used to measure how far rounding alone moves the rest of the run.
            pid, mat = tank.pid.to_numpy(), tank.material.to_numpy()
            fluid = mat == 1
            pid[fluid] = np.random.default_rng(case["repermute_seed"]).permutation(pid[fluid])
            tank.pid.from_numpy(pid)
        forces.append(tank.obstacle_force())
        if ms % 10 == 0:
            rec.heightmap(); hms.append(rec.hm.to_numpy())
        if ms % 20 == 0:
            vols.append(rec.volume_fields())
        if ms % 50 == 0:
            rec.snapshot(); snaps.append(rec.snap.to_numpy())
            vmax = tank.max_speed()
            if not vmax < 30 or not np.isfinite(forces[-1]).all():
                status = f"diverged at {ms / 1000:.2f} s (max speed {vmax:.3g} m/s)"
                break
    meta = dict(status=status, spacing_m=spacing, fluid_particles=int(tank.nwater),
                solid_particles=int(tank.nsolid), obstacle_particles=int(tank.nobstacle),
                steps=tank.steps, solver_iterations=tank.iterations, simulated_s=ms / 1000,
                wall_s=time.perf_counter() - started, snapshot_particles=k)
    np.savez_compressed(path, heightmap=np.array(hms, "f2"), force=np.array(forces, "f4"),
                        snapshots=np.array(snaps, "f2"), volume=np.array(vols, "f2"), volume_dt=0.02,
                        volume_grid=np.array([NX, NY, NZ, L, W, ZTOP]), heightmap_dt=0.01, force_dt=0.001, snapshot_dt=0.05,
                        params=json.dumps(case), meta=json.dumps(meta))
    return meta


def run(out, shard, shards, spacing, duration, k_snap):
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, device_memory_fraction=0.85)
    cases = json.loads((out / "cases.json").read_text())["cases"]
    for case in cases[shard::shards]:
        path = out / f"case-{case['id']:04d}.npz"
        if path.exists():
            continue
        meta = simulate(case, spacing, duration, k_snap, path)
        line = dict(id=case["id"], split=case["split"], **{k: meta[k] for k in
                                                          ("status", "fluid_particles", "steps", "wall_s")})
        with open(out / f"log-{shard}.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False, device_memory_fraction=0.85)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--train", type=int, default=100)
    a.add_argument("--interp", type=int, default=16)
    a.add_argument("--extrap", type=int, default=16)
    a.add_argument("--seed", type=int, default=2026)
    b = sub.add_parser("run")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--shards", type=int, default=1)
    b.add_argument("--spacing", type=float, default=0.01)
    b.add_argument("--duration", type=float, default=2.0)
    b.add_argument("--snapshot-particles", type=int, default=10000)
    args = p.parse_args()
    if args.cmd == "plan":
        plan(args.out, args.train, args.interp, args.extrap, args.seed)
    else:
        run(args.out, args.shard, args.shards, args.spacing, args.duration, args.snapshot_particles)


if __name__ == "__main__":
    main()
