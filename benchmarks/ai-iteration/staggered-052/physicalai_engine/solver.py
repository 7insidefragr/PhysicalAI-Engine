"""Headless 3-D WCSPH with a counting grid and a fixed obstacle."""
import math
import numpy as np
import taichi as ti

from .vendor.wcsph.WCSPH import WCSPHSolver


class Config(dict):
    get_cfg = dict.__getitem__


def lattice(lo, hi, spacing):
    """Cell-centred points exactly filling the specified rectangular volume."""
    lo, hi = np.array(lo), np.array(hi)
    count = np.maximum(1, np.rint((hi - lo) / spacing).astype(int))
    cell = (hi - lo) / count
    axes = [lo[k] + cell[k] * (np.arange(count[k]) + 0.5) for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), cell.prod()


@ti.data_oriented
class Tank:
    dim = 3
    material_fluid = 1
    material_solid = 0

    def __init__(self, spacing, height, dt, boxes=None, *, obstacle_spacing=None):
        self.particle_diameter = spacing
        self.support_radius = 2 * spacing
        # x along tank, y across it, z vertical. Dimensions in metres.
        water, volume = lattice([1.992, 0, 0], [3.22, 1, height], spacing)
        solid_spacing = spacing if obstacle_spacing is None else obstacle_spacing
        solids = [lattice(lo, hi, solid_spacing) for lo, hi in (
            boxes if boxes is not None else [([.744-.0805,.295,0], [.744+.0805,.698,.161])]
        )]
        obstacle = np.concatenate([xyz for xyz, volume_per_cell in solids])
        solid_volumes = np.concatenate([np.full(len(xyz),volume_per_cell) for xyz,volume_per_cell in solids])
        self.nwater = len(water)
        n = self.nwater + len(obstacle)
        self.cfg = Config(density0=1000., gravitation=[0., 0., -9.81],
                          stiffness=1000 * 28.**2 / 7, exponent=7., timeStepSize=dt,
                          viscosity=1e-6, surfaceTension=0.)
        self.grid_shape = tuple(math.ceil(l / self.support_radius) for l in (3.22, 1., 2.))
        cells = math.prod(self.grid_shape)
        self.count = ti.field(ti.i32, shape=cells)
        self.end = ti.field(ti.i32, shape=cells)
        self.ids = ti.field(ti.i32, shape=n)
        self.scan = (ti.algorithms.PrefixSumExecutor(cells)
                     if ti.lang.impl.current_cfg().arch == ti.cuda else None)
        for name in ("x", "v", "acceleration"):
            setattr(self, name, ti.Vector.field(3, ti.f32, shape=n))
        for name in ("m", "m_V", "density", "pressure"):
            setattr(self, name, ti.field(ti.f32, shape=n))
        self.material = ti.field(ti.i32, shape=n)
        self.is_dynamic = ti.field(ti.i32, shape=n)
        self.x.from_numpy(np.vstack((water, obstacle)).astype("f4"))
        vol = np.r_[np.full(len(water), volume), solid_volumes].astype("f4")
        self.m_V.from_numpy(vol)
        self.m.from_numpy(vol * 1000)
        self.density.fill(1000.)
        fluid = (np.arange(n) < self.nwater).astype("i4")
        self.is_dynamic.from_numpy(fluid)
        self.material.from_numpy(fluid)
        self.solver = WCSPHSolver(self)
        self.volume = volume

    @ti.func
    def is_static_rigid_body(self, p):
        return self.material[p] == 0

    @ti.func
    def is_dynamic_rigid_body(self, p):
        return False

    @ti.func
    def cell(self, p):
        upper = ti.Vector(self.grid_shape) - 1
        return ti.max(0, ti.min(upper, ti.cast(ti.floor(self.x[p] / self.support_radius), ti.i32)))

    @ti.func
    def index(self, c):
        return (c[0] * self.grid_shape[1] + c[1]) * self.grid_shape[2] + c[2]

    @ti.kernel
    def counts(self):
        for p in self.x:
            self.count[self.index(self.cell(p))] += 1
        for c in self.count:
            self.end[c] = self.count[c]

    @ti.kernel
    def serial_scan(self):
        ti.loop_config(serialize=True)
        for i in range(1, self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]):
            self.end[i] += self.end[i - 1]

    @ti.kernel
    def scatter(self):
        for p in self.x:
            c = self.index(self.cell(p))
            rank = ti.atomic_sub(self.count[c], 1)
            self.ids[self.end[c] - rank] = p

    @ti.func
    def for_all_neighbors(self, p, task: ti.template(), result: ti.template()):
        center = self.cell(p)
        for delta in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
            c = center + delta
            if (c >= 0).all() and (c < ti.Vector(self.grid_shape)).all():
                idx = self.index(c)
                start = 0
                if idx > 0:
                    start = self.end[idx - 1]
                for k in range(start, self.end[idx]):
                    j = self.ids[k]
                    if p[0] != j and (self.x[p] - self.x[j]).norm_sqr() < self.support_radius**2:
                        task(p, j, result)

    @ti.kernel
    def tank_walls(self):
        # Slip walls place particle centres half a spacing inside; the roof is open.
        for p in range(self.nwater):
            for a in ti.static(range(3)):
                pad = self.particle_diameter * 0.5
                if self.x[p][a] < pad:
                    self.x[p][a] = pad
                    self.v[p][a] = ti.max(self.v[p][a], 0.)
                if ti.static(a < 2):
                    upper = ti.static((3.22, 1.)[a]) - pad
                    if self.x[p][a] > upper:
                        self.x[p][a] = upper
                        self.v[p][a] = ti.min(self.v[p][a], 0.)

    def step(self):
        self.count.fill(0)
        self.counts()
        if self.scan is None:
            self.serial_scan()
        else:
            self.scan.run(self.end)
        self.scatter()
        self.solver.substep()
        self.tank_walls()
