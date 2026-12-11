"""Scene-driven particle system for the vendored WCSPH solver.

This mirrors :class:`physicalai_engine.solver.Tank` (same neighbour grid, same solver
kernels) but takes its particles, domain, wall types, inflows and force groups from a
scene spec instead of hard-coding SPHERIC Test 02. ``Tank`` itself is unchanged.
"""
import math

import numpy as np
import taichi as ti

from ..vendor.wcsph.WCSPH import WCSPHSolver

FLUID, SOLID, INACTIVE = 1, 0, 2


class _Config(dict):
    get_cfg = dict.__getitem__


@ti.data_oriented
class SceneTank:
    dim = 3
    material_fluid = FLUID
    material_solid = SOLID

    def __init__(self, built):
        spec = built.spec
        s = built.spacing
        self.particle_diameter = s
        self.support_radius = 2 * s
        self.volume = float(built.fluid_volume.mean()) if len(built.fluid) else s ** 3
        lo = np.asarray(spec["domain"]["min"], float)
        hi = np.asarray(spec["domain"]["max"], float)
        self.lo, self.hi = lo, hi
        self.lo_list, self.hi_list = lo.tolist(), hi.tolist()
        # The neighbour grid extends 2 cells past the domain so wall particles outside it bin correctly.
        margin = 2 * self.support_radius
        self.grid_lo = (lo - margin).tolist()
        walls = spec["domain"]["walls"]
        self.open_min = tuple(int(walls[a + "_min"] == "open") for a in "xyz")
        self.open_max = tuple(int(walls[a + "_max"] == "open") for a in "xyz")
        self.park = (lo - 10 * (hi - lo).max()).tolist()
        material = spec["fluid"]["material"]
        rho0 = float(material["density"])
        self.density0 = rho0
        self.cfg = _Config(density0=rho0, gravitation=[float(g) for g in spec["gravity"]],
                           stiffness=rho0 * built.speed_of_sound ** 2 / 7, exponent=7.,
                           timeStepSize=built.dt, viscosity=float(built.effective_viscosity),
                           surfaceTension=float(material["surface_tension"]))

        self.nwater = len(built.fluid)
        self.reserve = built.reserve
        self.nsolid = len(built.solid)
        self.built_single_layer = built.solid_single_layer
        n = self.nwater + self.reserve + self.nsolid
        self.n = n
        self.nbodies = max(1, len(built.body_ids))
        self.grid_shape = tuple(int(max(1, math.ceil((hi[k] - lo[k] + 2 * margin) / self.support_radius)))
                                for k in range(3))
        cells = math.prod(self.grid_shape)
        self.count = ti.field(ti.i32, shape=cells)
        self.end = ti.field(ti.i32, shape=cells)
        self.ids = ti.field(ti.i32, shape=n)
        self.scan = (ti.algorithms.PrefixSumExecutor(cells)
                     if ti.lang.impl.current_cfg().arch == ti.cuda else None)
        for name in ("x", "v", "acceleration", "home"):
            setattr(self, name, ti.Vector.field(3, ti.f32, shape=n))
        for name in ("m", "m_V", "density", "pressure"):
            setattr(self, name, ti.field(ti.f32, shape=n))
        self.material = ti.field(ti.i32, shape=n)
        self.is_dynamic = ti.field(ti.i32, shape=n)
        self.group = ti.field(ti.i32, shape=n)
        self.force = ti.Vector.field(3, ti.f32, shape=self.nbodies)
        self.active_count = ti.field(ti.i32, shape=())

        # Layout: [initial fluid | inflow reserve | solid]
        reserve_home = [np.tile(f.template, (f.emissions, 1)) for f in built.inflows]
        reserve_home = np.vstack(reserve_home) if reserve_home else np.zeros((0, 3))
        x = np.vstack([built.fluid, np.tile(self.park, (self.reserve, 1)), built.solid]).astype("f4")
        home = np.vstack([built.fluid, reserve_home, built.solid]).astype("f4")
        mat = np.r_[np.full(self.nwater, FLUID), np.full(self.reserve, INACTIVE), np.full(self.nsolid, SOLID)]
        v0 = np.zeros((n, 3), "f4")
        v0[:self.nwater] = spec["fluid"]["initial_velocity"]
        self.x.from_numpy(x)
        self.home.from_numpy(home)
        self.v.from_numpy(v0)
        self.material.from_numpy(mat.astype("i4"))
        self.is_dynamic.from_numpy((mat == FLUID).astype("i4"))
        self.group.from_numpy(np.r_[np.full(self.nwater + self.reserve, -1), built.solid_group].astype("i4"))
        reserve_vol = [np.full(len(f.template) * f.emissions, f.cell_volume) for f in built.inflows]
        # np.concatenate, not np.r_[a, *b, c]: starred subscripts need Python 3.11 and the package supports 3.9.
        vol = np.concatenate([built.fluid_volume, *reserve_vol, np.full(self.nsolid, s ** 3)]).astype("f4")
        self.m_V.from_numpy(vol)
        self.m.from_numpy(vol * rho0)
        self.density.fill(rho0)
        self.solver = WCSPHSolver(self)
        # Emission bookkeeping, one entry per inflow, in reserve order.
        self.inflows = []
        offset = self.nwater
        for f in built.inflows:
            self.inflows.append(dict(spec=f, first=offset, size=len(f.template), emitted=int(f.first_layer_filled)))
            offset += len(f.template) * f.emissions
        self.time = 0.0
        self.track_forces = False
        self._rebuild_grid()
        if self.nsolid:
            self._boundary_volumes()

    # ---- hooks used by the vendored solver --------------------------------------------
    @ti.func
    def is_static_rigid_body(self, p):
        # Inactive reserve particles are skipped exactly like static walls.
        return self.material[p] != FLUID

    @ti.func
    def is_dynamic_rigid_body(self, p):
        return False

    @ti.func
    def cell(self, p):
        upper = ti.Vector(self.grid_shape) - 1
        origin = ti.Vector(self.grid_lo, dt=ti.f32)
        return ti.max(0, ti.min(upper, ti.cast(ti.floor((self.x[p] - origin) / self.support_radius), ti.i32)))

    @ti.func
    def index(self, c):
        return (c[0] * self.grid_shape[1] + c[1]) * self.grid_shape[2] + c[2]

    @ti.kernel
    def counts(self):
        for p in self.x:
            if self.material[p] != INACTIVE:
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
            if self.material[p] != INACTIVE:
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

    # ---- scene-specific kernels -------------------------------------------------------
    @ti.func
    def _solid_kernel_sum(self, p_i, p_j, ret: ti.template()):
        if self.material[p_j] == SOLID:
            ret += self.solver.cubic_kernel((self.x[p_i] - self.x[p_j]).norm())

    @ti.kernel
    def _boundary_volume_kernel(self):
        for p in ti.grouped(self.x):
            if self.material[p] == SOLID:
                total = self.solver.cubic_kernel(0.0)
                self.for_all_neighbors(p, self._solid_kernel_sum, total)
                self.m_V[p] = 1.0 / total

    def _boundary_volumes(self):
        """Akinci et al. 2012 volumes for single-layer (surface-sampled) bodies only.

        On a wall three or more lattice layers thick, 1 / sum(W) over-weights the front layer:
        liquid resting on such a floor reads ~2.6 % over-dense and the free surface lifts by
        centimetres. Lattice-filled bodies and domain walls therefore keep their cell volume.
        """
        single = self.built_single_layer
        if single is None or not single.any():
            return
        lattice_volume = self.m_V.to_numpy()
        self._boundary_volume_kernel()
        akinci = self.m_V.to_numpy()
        solid = slice(self.n - self.nsolid, self.n)
        lattice_volume[solid] = np.where(single, akinci[solid], lattice_volume[solid])
        self.m_V.from_numpy(lattice_volume)

    @ti.func
    def _force_task(self, p_i, p_j, ret: ti.template()):
        if self.material[p_j] == SOLID and self.group[p_j] >= 0:
            rho0 = self.solver.density_0
            dpi = self.pressure[p_i] / self.density[p_i] ** 2
            dpj = self.pressure[p_i] / rho0 ** 2
            a = -rho0 * self.m_V[p_j] * (dpi + dpj) * self.solver.cubic_kernel_derivative(self.x[p_i] - self.x[p_j])
            self.force[self.group[p_j]] += -self.m[p_i] * a
        ret += 0.0

    @ti.kernel
    def _accumulate_forces(self):
        for p in ti.grouped(self.x):
            if self.material[p] == FLUID:
                dummy = 0.0
                self.for_all_neighbors(p, self._force_task, dummy)

    @ti.kernel
    def _walls(self):
        lo = ti.Vector(self.lo_list, dt=ti.f32)
        hi = ti.Vector(self.hi_list, dt=ti.f32)
        park = ti.Vector(self.park, dt=ti.f32)
        pad = self.particle_diameter * 0.5
        for p in self.x:
            if self.material[p] == FLUID:
                leave = 0
                for a in ti.static(range(3)):
                    if self.x[p][a] < lo[a] + pad:
                        if ti.static(self.open_min[a]):
                            if self.x[p][a] < lo[a]:
                                leave = 1
                        else:
                            self.x[p][a] = lo[a] + pad
                            self.v[p][a] = ti.max(self.v[p][a], 0.)
                    if self.x[p][a] > hi[a] - pad:
                        if ti.static(self.open_max[a]):
                            if self.x[p][a] > hi[a]:
                                leave = 1
                        else:
                            self.x[p][a] = hi[a] - pad
                            self.v[p][a] = ti.min(self.v[p][a], 0.)
                if leave:
                    self.material[p] = INACTIVE
                    self.is_dynamic[p] = 0
                    self.x[p] = park
                    self.v[p] = ti.Vector([0., 0., 0.])

    @ti.kernel
    def _activate(self, first: ti.i32, size: ti.i32, vx: ti.f32, vy: ti.f32, vz: ti.f32):
        for k in range(size):
            p = first + k
            self.x[p] = self.home[p]
            self.v[p] = ti.Vector([vx, vy, vz])
            self.material[p] = FLUID
            self.is_dynamic[p] = 1
            self.density[p] = self.solver.density_0
            self.pressure[p] = 0.0

    @ti.kernel
    def _drive(self, lx: ti.f32, ly: ti.f32, lz: ti.f32, hx: ti.f32, hy: ti.f32, hz: ti.f32,
               vx: ti.f32, vy: ti.f32, vz: ti.f32):
        lo = ti.Vector([lx, ly, lz])
        hi = ti.Vector([hx, hy, hz])
        for p in self.x:
            if self.material[p] == FLUID and (self.x[p] >= lo).all() and (self.x[p] <= hi).all():
                self.v[p] = ti.Vector([vx, vy, vz])

    @ti.kernel
    def _count_active(self):
        self.active_count[None] = 0
        for p in self.x:
            if self.material[p] == FLUID:
                self.active_count[None] += 1

    # ---- driver -----------------------------------------------------------------------
    def _rebuild_grid(self):
        self.count.fill(0)
        self.counts()
        if self.scan is None:
            self.serial_scan()
        else:
            self.scan.run(self.end)
        self.scatter()

    def _inflows(self):
        eps = 1e-9
        for f in self.inflows:
            spec = f["spec"]
            if spec.start - eps <= self.time <= spec.end + eps:
                due = min(spec.emissions, int(math.floor((self.time - spec.start) / spec.period + eps)) + 1)
                while f["emitted"] < due:
                    first = f["first"] + f["emitted"] * f["size"]
                    self._activate(first, f["size"], *map(float, spec.velocity))
                    f["emitted"] += 1
                self._drive(*map(float, spec.lo), *map(float, spec.hi), *map(float, spec.velocity))

    def step(self):
        if self.inflows:
            self._inflows()
        self._rebuild_grid()
        solver = self.solver
        solver.compute_densities()
        solver.compute_non_pressure_forces()
        solver.compute_pressure_forces()
        if self.track_forces:
            self._accumulate_forces()
        solver.advect()
        self._walls()
        self.time += solver.dt[None]

    def fluid_state(self):
        """Positions, pressures and volumes of active liquid particles (host copies)."""
        live = self.material.to_numpy() == FLUID
        return self.x.to_numpy()[live], self.pressure.to_numpy()[live], self.m_V.to_numpy()[live]
