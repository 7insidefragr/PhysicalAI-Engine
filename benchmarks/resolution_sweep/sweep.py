"""Push the current WCSPH solver to its finest resolution on SPHERIC Test 02.

Two variants share one integrator, kernel, equation of state and time-step rule:

* ``asis``  - ``physicalai_engine.solver.Tank`` exactly as on main (slip walls by
  position clamping only, physical viscosity 1e-6 m^2/s).
* ``fixed`` - the same solver with the two implementation gaps closed and nothing
  else: three layers of wall particles on the floor and side walls (lattice cell
  volumes, the same treatment the obstacle already gets) and Monaghan
  artificial viscosity alpha mapped onto the existing laminar term, as in PR 1.

Gauges H1-H4 use the repository's cubic-kernel 0.5 isosurface. Pressure sensors
P1-P8 use a Shepard-normalised kernel interpolation of particle pressure one
particle spacing in front of each sensor face. Both are evaluated on the GPU so
that multi-million-particle runs are not limited by host transfers.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import taichi as ti

from physicalai_engine.fast_sph import FastTank
from physicalai_engine.solver import Tank, lattice

SOUND = 28.0
L, W, H_TANK = 3.22, 1.0, 1.0
GAUGES = np.array([[0.496, 0.5], [0.992, 0.5], [1.488, 0.5], [2.638, 0.5]], "f4")
Y_P = 0.471  # 0.295 + 0.176 (Issa & Violeau, Fig. 7)
SENSORS = np.array([[0.8245, Y_P, z] for z in (0.021, 0.061, 0.101, 0.141)]
                   + [[x, Y_P, 0.161] for x in (0.8035, 0.7635, 0.7235, 0.6835)], "f4")
NORMALS = np.array([[1, 0, 0]] * 4 + [[0, 0, 1]] * 4, "f4")


@ti.data_oriented
class FixedTank(Tank):
    """Tank with wall particles and artificial viscosity; solver kernels untouched."""

    def __init__(self, spacing, height, dt, alpha, layers=3):
        s = spacing
        self.particle_diameter = s
        self.support_radius = 2 * s
        water, volume = lattice([1.992, 0, 0], [3.22, 1, height], s)
        obstacle, obstacle_cell = lattice([0.744 - 0.0805, 0.295, 0], [0.744 + 0.0805, 0.698, 0.161], s)
        d = layers * s
        walls = [lattice([-d, -d, -d], [L + d, W + d, 0], s),
                 lattice([-d, -d, 0], [0, W + d, H_TANK], s),
                 lattice([L, -d, 0], [L + d, W + d, H_TANK], s),
                 lattice([0, -d, 0], [L, 0, H_TANK], s),
                 lattice([0, W, 0], [L, W + d, H_TANK], s)]
        solid = np.vstack([obstacle] + [w[0] for w in walls])
        # Every wall particle carries its own lattice cell volume, exactly as the obstacle
        # already does on main. (Akinci 2012 volumes over-weight the front layer of a
        # three-layer wall: the floor reads 2.6 % over-dense and lifts the reservoir.)
        solid_volume = np.concatenate([np.full(len(obstacle), obstacle_cell)]
                                      + [np.full(len(p), c) for p, c in walls])
        self.nwater = len(water)
        self.nsolid = len(solid)
        n = self.nwater + self.nsolid
        self.cfg = dict(density0=1000., gravitation=[0., 0., -9.81],
                        stiffness=1000 * SOUND ** 2 / 7, exponent=7., timeStepSize=dt,
                        viscosity=1e-6 + alpha * 2 * s * SOUND / 10, surfaceTension=0.)
        self.cfg = type("Cfg", (dict,), {"get_cfg": dict.__getitem__})(self.cfg)
        margin = d + self.support_radius
        self.origin = [-margin] * 3
        self.grid_shape = tuple(math.ceil((ext + 2 * margin) / self.support_radius)
                                for ext in (L, W, 1.6))
        cells = math.prod(self.grid_shape)
        self.count = ti.field(ti.i32, shape=cells)
        self.end = ti.field(ti.i32, shape=cells)
        self.ids = ti.field(ti.i32, shape=n)
        self.scan = ti.algorithms.PrefixSumExecutor(cells)
        for name in ("x", "v", "acceleration"):
            setattr(self, name, ti.Vector.field(3, ti.f32, shape=n))
        for name in ("m", "m_V", "density", "pressure"):
            setattr(self, name, ti.field(ti.f32, shape=n))
        self.material = ti.field(ti.i32, shape=n)
        self.is_dynamic = ti.field(ti.i32, shape=n)
        self.x.from_numpy(np.vstack((water, solid)).astype("f4"))
        vol = np.r_[np.full(self.nwater, volume), solid_volume].astype("f4")
        self.m_V.from_numpy(vol)
        self.m.from_numpy(vol * 1000)
        self.density.fill(1000.)
        fluid = (np.arange(n) < self.nwater).astype("i4")
        self.is_dynamic.from_numpy(fluid)
        self.material.from_numpy(fluid)
        from physicalai_engine.vendor.wcsph.WCSPH import WCSPHSolver
        self.solver = WCSPHSolver(self)
        self.volume = volume

    @ti.func
    def cell(self, p):
        upper = ti.Vector(self.grid_shape) - 1
        origin = ti.Vector(self.origin, dt=ti.f32)
        return ti.max(0, ti.min(upper, ti.cast(ti.floor((self.x[p] - origin) / self.support_radius), ti.i32)))



@ti.data_oriented
class Probes:
    def __init__(self, tank, samples):
        self.t = tank
        s = tank.particle_diameter
        self.dz = s / 4
        self.nlev = int(math.ceil(1.2 / self.dz)) + 1
        self.gauges = ti.Vector.field(2, ti.f32, shape=len(GAUGES))
        self.gauges.from_numpy(GAUGES)
        self.points = ti.Vector.field(3, ti.f32, shape=len(SENSORS))
        self.points.from_numpy(SENSORS + NORMALS * s)
        self.occ = ti.field(ti.f32, shape=(len(GAUGES), self.nlev))
        self.p_sum = ti.field(ti.f32, shape=(samples, len(SENSORS)))
        self.w_sum = ti.field(ti.f32, shape=(samples, len(SENSORS)))
        self.vmax = ti.field(ti.f32, shape=())

    @ti.kernel
    def occupancy(self):
        for g, k in self.occ:
            self.occ[g, k] = 0.0
        h = self.t.support_radius
        for p in range(self.t.x.shape[0]):
            if self.t.material[p] != 1:
                continue
            xp = self.t.x[p]
            for g in ti.static(range(len(GAUGES))):
                d2 = (xp[0] - self.gauges[g][0]) ** 2 + (xp[1] - self.gauges[g][1]) ** 2
                if d2 < h * h:
                    k0 = ti.max(0, ti.cast(ti.floor((xp[2] - h) / self.dz), ti.i32))
                    k1 = ti.min(self.nlev - 1, ti.cast(ti.floor((xp[2] + h) / self.dz), ti.i32) + 1)
                    for k in range(k0, k1 + 1):
                        r = ti.sqrt((k * self.dz - xp[2]) ** 2 + d2)
                        self.occ[g, k] += self.t.m_V[p] * self.t.solver.cubic_kernel(r)

    @ti.kernel
    def pressure(self, i: ti.i32):
        h = self.t.support_radius
        for p in range(self.t.x.shape[0]):
            if self.t.material[p] != 1:
                continue
            xp = self.t.x[p]
            for q in ti.static(range(len(SENSORS))):
                r = (xp - self.points[q]).norm()
                if r < h:
                    w = self.t.m_V[p] * self.t.solver.cubic_kernel(r)
                    self.p_sum[i, q] += w * self.t.pressure[p]
                    self.w_sum[i, q] += w

    @ti.kernel
    def max_speed(self):
        self.vmax[None] = 0.0
        for p in range(self.t.x.shape[0]):
            if self.t.material[p] != 1:
                continue
            v = self.t.v[p].norm()
            if not (v < 1e30):  # NaN or inf
                v = 1e30
            ti.atomic_max(self.vmax[None], v)

    def heights(self):
        occ = self.occ.to_numpy()
        out = []
        for row in occ:
            wet = np.flatnonzero(row >= 0.5)
            if not len(wet) or wet[-1] + 1 >= len(row):
                out.append(0.0 if not len(wet) else np.nan)
                continue
            i = wet[-1]
            out.append(i * self.dz + self.dz * (row[i] - 0.5) / (row[i] - row[i + 1]))
        return out


def run(variant, n_layers, duration, alpha, out, gpu_fraction):
    spacing = 0.55 / n_layers
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False,
            device_memory_fraction=gpu_fraction, offline_cache=True)
    started = time.perf_counter()
    # The repository's acoustic estimate, rounded down to land on a 1 ms output grid.
    estimate = 0.24 * spacing / (SOUND + math.sqrt(2 * 9.81 * 0.55))
    per_ms = math.ceil(1e-3 / estimate)
    dt = 1e-3 / per_ms
    if variant == "asis":
        tank = Tank(spacing, 0.55, dt)
        nsolid = int(tank.x.shape[0] - tank.nwater)
    elif variant == "fixed":
        tank = FixedTank(spacing, 0.55, dt, alpha)
        nsolid = tank.nsolid
    else:
        tank = FastTank(spacing, 0.55, scheme="wcsph" if variant == "fast" else "dfsph", alpha=alpha)
        nsolid = tank.nsolid
    nms = round(duration * 1000)
    probes = Probes(tank, nms + 1)
    probes.occupancy()
    heights = [probes.heights()]
    probes.pressure(0)
    ti.sync()
    setup_s = time.perf_counter() - started
    status, step_s = "ok", 0.0
    tick = time.perf_counter()
    for ms in range(1, nms + 1):
        if variant in ("fast", "dfsph"):
            tank.advance_ms()
        else:
            for _ in range(per_ms):
                tank.step()
        probes.pressure(ms)
        if ms % 10 == 0:
            probes.occupancy()
            heights.append(probes.heights())
            if ms % 100 == 0:
                probes.max_speed()
                vmax = probes.vmax[None]
                elapsed = time.perf_counter() - tick
                print(json.dumps(dict(t=ms / 1000, vmax=round(vmax, 3), elapsed_s=round(elapsed, 1),
                                      eta_s=round(elapsed / ms * (nms - ms)))), flush=True)
                if not vmax < 50:
                    status = f"diverged at {ms / 1000:.2f} s (max speed {vmax:.3g} m/s)"
                    break
    ti.sync()
    step_s = time.perf_counter() - tick
    done_ms = ms if status == "ok" else ms
    p_sum, w_sum = probes.p_sum.to_numpy()[:done_ms + 1], probes.w_sum.to_numpy()[:done_ms + 1]
    pressure = np.where(w_sum > 0.3, p_sum / np.maximum(w_sum, 1e-12), 0.0)
    meta = dict(variant=variant, layers=n_layers, spacing_m=spacing, alpha=alpha if variant != "asis" else 0.0,
                fluid_particles=int(tank.nwater), solid_particles=nsolid,
                dt_s=done_ms / 1000 / getattr(tank, "steps", done_ms * per_ms),  # mean step
                steps=getattr(tank, "steps", done_ms * per_ms),
                solver_iterations=getattr(tank, "iterations", None), simulated_s=done_ms / 1000, status=status,
                setup_s=setup_s, step_s=step_s, wall_s=time.perf_counter() - started,
                gpu=ti.lang.impl.current_cfg().arch.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, height_t=np.arange(len(heights)) * 0.01, heights=np.array(heights),
                        pressure_t=np.arange(len(pressure)) * 1e-3, pressure=pressure,
                        shepard=w_sum, meta=json.dumps(meta))
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["asis", "fixed", "fast", "dfsph"], required=True)
    p.add_argument("--layers", type=int, required=True, help="Particles across the 0.55 m water depth")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.02)
    p.add_argument("--gpu-fraction", type=float, default=0.9)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.variant, a.layers, a.duration, a.alpha, a.out, a.gpu_fraction)


if __name__ == "__main__":
    main()
