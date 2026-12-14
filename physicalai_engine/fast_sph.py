"""Cell-sorted GPU SPH for SPHERIC Test 02: optimized WCSPH and DFSPH.

Same discretization as ``benchmarks/resolution_sweep/sweep.py --variant fixed``:
cubic spline with support 2x spacing, three layers of wall particles carrying their
lattice cell volume, the fixed obstacle, laminar viscosity with Monaghan alpha folded
in, and slip-wall clamping as a safety net.

Engineering changes relative to the vendored solver (results should not change):
* particles are physically reordered by cell every step (coherent memory access);
* the three cells along z are contiguous, so a neighbour query scans 9 ranges, not 27;
* the zero-coefficient surface-tension term is gone, viscosity and pressure share
  one neighbour pass, and the equation of state is evaluated in the density pass.

``scheme="dfsph"`` replaces the equation of state with the divergence-free SPH
pressure solve of Bender & Koschier (2015, 2017): a divergence solve and a
constant-density solve per step and a velocity-based CFL time step.
"""
import math

import numpy as np
import taichi as ti

from .solver import lattice

L, W, H_TANK = 3.22, 1.0, 1.0
RHO0 = 1000.0


ERR_SCALE = 2.0 ** 32  # fixed-point scale for the solver error sums


def obstacle_footprint(shape, x, y, lo, hi):
    """Which points (x, y) of the obstacle's bounding box are inside the obstacle.

    box       the whole bounding box
    cylinder  the vertical elliptic cylinder inscribed in the box
    wedge     a triangular prism: full width at the low-x face, narrowing to an edge at the high-x
              face, which points at the oncoming water (the column sits at high x)
    """
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    ax, ay = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
    if shape == "box":
        return np.ones(len(x), bool)
    if shape == "cylinder":
        return ((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2 <= 1.0
    if shape == "wedge":
        return np.abs(y - cy) <= ay * (hi[0] - x) / (hi[0] - lo[0])
    raise ValueError(shape)


_FACES = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
ZONE_BANDS = 4  # height bands per face direction


def obstacle_surface(occ, lo, cell, top):
    """Wetted surface of a lattice obstacle.

    occ: (nx, ny, nz) bool, which lattice cells hold an obstacle particle (C order, as lattice());
    lo, cell: lattice origin and cell size. Returns, for the occupied cells in C order:
    area (m^2), outward normal, zone and owner (index of the surface particle that a particle's
    force is credited to: itself on the surface, the nearest surface cell up to three cells deep,
    -1 deeper). Faces against the tank floor or side walls are not wetted. Zone = face direction
    (+x, -x, +y, -y, +z, -z) * ZONE_BANDS + height band (0 at the floor, top = obstacle top).
    """
    pad = np.pad(occ, 1)
    n = occ.shape
    ijk = np.indices(n).reshape(3, -1).T
    centre = np.asarray(lo) + (ijk + 0.5) * cell
    face_area = np.array([cell[1] * cell[2], cell[0] * cell[2], cell[0] * cell[1]])
    occ_flat = occ.reshape(-1)
    area6 = np.zeros((len(ijk), 6))
    for k, d in enumerate(_FACES):
        nb = pad[1 + d[0]:1 + d[0] + n[0], 1 + d[1]:1 + d[1] + n[1], 1 + d[2]:1 + d[2] + n[2]].reshape(-1)
        face = centre + 0.5 * d * cell
        inside_tank = (face[:, 0] > 1e-9) & (face[:, 0] < L - 1e-9) & (face[:, 1] > 1e-9) & (face[:, 1] < W - 1e-9) \
            & (face[:, 2] > 1e-9)
        area6[:, k] = np.where(occ_flat & ~nb & inside_tank, face_area[abs(d).argmax()], 0.0)
    area = area6.sum(1)
    normal = area6 @ _FACES
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    band = np.clip((centre[:, 2] / max(top, 1e-9) * ZONE_BANDS).astype(int), 0, ZONE_BANDS - 1)
    zone = area6.argmax(1) * ZONE_BANDS + band
    # Owner: surface cells own themselves; inner cells take a labelled 6-neighbour, three passes deep.
    owner = np.where(area > 0, np.arange(len(ijk)), -1).reshape(n)
    occ3 = occ.copy()
    for _ in range(3):
        po = np.pad(owner, 1, constant_values=-1)
        for d in _FACES:
            nb = po[1 + d[0]:1 + d[0] + n[0], 1 + d[1]:1 + d[1] + n[1], 1 + d[2]:1 + d[2] + n[2]]
            take = occ3 & (owner < 0) & (nb >= 0)
            owner[take] = nb[take]
    sel = occ_flat
    # Re-index owners from full-lattice ids to occupied-particle ids.
    remap = np.full(len(ijk), -1)
    remap[sel] = np.arange(sel.sum())
    own = owner.reshape(-1)[sel]
    own = np.where(own >= 0, remap[np.maximum(own, 0)], -1)
    return dict(position=centre[sel], area=area[sel], normal=normal[sel], zone=zone[sel], owner=own,
                face_area=area6[sel], band=band[sel])


@ti.data_oriented
class FastTank:
    material_fluid = 1

    def __init__(self, spacing, height=0.55, scheme="wcsph", alpha=0.02, sound=28.0, cfl=0.4,
                 density_tol=5e-4, divergence_tol=1e-3, max_iter=100, layers=3,
                 water_x0=1.992, obstacle=((0.744 - 0.0805, 0.295, 0.0), (0.744 + 0.0805, 0.698, 0.161)),
                 seed=0, obstacle_shape="box", obstacle_geom=None, clamp_pad=None):
        """``recording`` (set it with start_recording) makes every applied pressure iteration also
        add up the impulse it passes to the solids; it only reads solver state, so the run is the
        same with or without it."""
        if scheme not in ("wcsph", "dfsph"):
            raise ValueError(scheme)
        s = spacing
        self.scheme = scheme
        self.particle_diameter = s
        self.support_radius = h = 2 * s
        self.cfl, self.sound = cfl, sound
        self.density_tol, self.divergence_tol, self.max_iter = density_tol, divergence_tol, max_iter
        water, volume = lattice([water_x0, 0, 0], [L, W, height], s)
        if obstacle_geom is not None:
            # Any obstacle built by physicalai_engine.geometry (union of prisms minus cuts).
            from .geometry import bounds, occupancy
            lo, hi = bounds(obstacle_geom)
            obstacle, ocell = lattice(list(lo), list(hi), s)
            keep = occupancy(obstacle_geom, obstacle[:, 0], obstacle[:, 1], obstacle[:, 2])
        else:
            lo, hi = obstacle
            obstacle, ocell = lattice(list(lo), list(hi), s)
            keep = obstacle_footprint(obstacle_shape, obstacle[:, 0], obstacle[:, 1], lo, hi)
        obstacle = obstacle[keep]
        if len(obstacle) and water_x0 < hi[0] + s and height > 0:
            # Water that starts on top of the obstacle (still-water checks fill the whole tank):
            # drop liquid particles closer than one spacing to an obstacle particle. Dam-break cases
            # start with the column clear of the obstacle, so this changes nothing for them.
            from scipy.spatial import cKDTree
            near = cKDTree(obstacle).query(water, distance_upper_bound=0.99 * s)[0] < np.inf
            water = water[~near]
        count = np.maximum(1, np.rint((np.array(hi) - np.array(lo)) / s).astype(int))
        self.surface = obstacle_surface(keep.reshape(tuple(count)), lo, (np.array(hi) - np.array(lo)) / count, hi[2])
        self.moment_origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        self.nobstacle = len(obstacle)
        d = layers * s
        walls = [lattice([-d, -d, -d], [L + d, W + d, 0], s),
                 lattice([-d, -d, 0], [0, W + d, H_TANK], s),
                 lattice([L, -d, 0], [L + d, W + d, H_TANK], s),
                 lattice([0, -d, 0], [L, 0, H_TANK], s),
                 lattice([0, W, 0], [L, W + d, H_TANK], s)]
        solid = np.vstack([obstacle] + [w[0] for w in walls])
        solid_vol = np.concatenate([np.full(len(obstacle), ocell)] + [np.full(len(p), c) for p, c in walls])
        self.nwater, self.nsolid = len(water), len(solid)
        self.n = n = self.nwater + self.nsolid
        self.volume = volume
        self.nu = 1e-6 + alpha * h * sound / 10
        self.B = RHO0 * sound ** 2 / 7
        self.k = 8 / math.pi / h ** 3
        self.kd = 6 * self.k
        margin = d + h
        self.origin = [-margin] * 3
        self.grid = tuple(math.ceil((e + 2 * margin) / h) for e in (L, W, 1.6))
        cells = math.prod(self.grid)

        f3 = lambda: ti.Vector.field(3, ti.f32, shape=n)
        f1 = lambda: ti.field(ti.f32, shape=n)
        self.x, self.v, self.acc, self.xb, self.vb = f3(), f3(), f3(), f3(), f3()
        self.m_V, self.volb, self.density, self.pressure = f1(), f1(), f1(), f1()
        self.factor, self.kappa, self.ksum = f1(), f1(), f1()
        self.material, self.matb = ti.field(ti.i32, shape=n), ti.field(ti.i32, shape=n)
        self.pid, self.pidb = ti.field(ti.i32, shape=n), ti.field(ti.i32, shape=n)
        self.force = ti.Vector.field(3, ti.f32, shape=())
        self.nn = ti.field(ti.i32, shape=n)
        self.cell_of = ti.field(ti.i32, shape=n)
        self.count = ti.field(ti.i32, shape=cells)
        self.end = ti.field(ti.i32, shape=cells)
        self.scan = ti.algorithms.PrefixSumExecutor(cells)
        self.err_sum = ti.field(ti.f32, shape=())
        # Solver error sums are accumulated as fixed-point integers: integer atomics give the same
        # total in any order, so the iteration count (and the run) does not depend on thread timing.
        self.err_acc = ti.field(ti.i64, shape=())
        self.vmax = ti.field(ti.f32, shape=())
        self.dt = ti.field(ti.f32, shape=())
        # Wall clamp position, measured from the wall surface. The default (half a spacing) is where
        # the first liquid layer starts, so in still water the clamp holds about half the weight that
        # the floor's pressure should carry; 0 puts it at the wall surface, a pure safety net.
        self.clamp_pad = ti.field(ti.f32, shape=())
        self.clamp_pad[None] = s * 0.5 if clamp_pad is None else clamp_pad
        # Force record. imp / ang: impulse (N s) and its moment about moment_origin (N m s) passed
        # to the solids by applied pressure iterations: [obstacle divergence, obstacle density,
        # walls divergence, walls density]. obs_imp: the same per obstacle particle (both solves).
        # mom: fluid [momentum, angular momentum about the origin, first mass moment].
        self.recording = False
        self.imp = ti.Vector.field(3, ti.f64, shape=4)
        self.ang = ti.Vector.field(3, ti.f64, shape=4)
        self.obs_imp = ti.Vector.field(3, ti.f64, shape=max(self.nobstacle, 1))
        self.mom = ti.Vector.field(3, ti.f64, shape=3)
        self.rec_slot = ti.field(ti.i32, shape=())
        self.rec_dt = ti.field(ti.f32, shape=())
        self.rec_origin = ti.Vector.field(3, ti.f64, shape=())
        self.rec_origin[None] = list(self.moment_origin)

        self.x.from_numpy(np.vstack((water, solid)).astype("f4"))
        self.m_V.from_numpy(np.r_[np.full(self.nwater, volume), solid_vol].astype("f4"))
        # 1 = fluid, 2 = obstacle, 0 = tank wall. Every "solid" test below is material != 1.
        mat = np.zeros(n, "i4")
        mat[:self.nwater] = 1
        mat[self.nwater:self.nwater + self.nobstacle] = 2
        self.material.from_numpy(mat)
        # Fluid ids are a random permutation, so ids < k are a uniform random subset of k particles.
        ids = np.arange(n, dtype="i4")
        ids[:self.nwater] = np.random.default_rng(seed).permutation(self.nwater)
        self.pid.from_numpy(ids)
        self.density.fill(RHO0)
        self.solver = self  # probes call self.t.solver.cubic_kernel
        self.time = 0.0
        self.steps = 0
        self.iterations = [0, 0]  # divergence, density

    # ---------------------------------------------------------------- kernels
    @ti.func
    def cubic_kernel(self, r):
        q = r / self.support_radius
        res = 0.0
        if q <= 1.0:
            if q <= 0.5:
                res = self.k * (6.0 * q * q * q - 6.0 * q * q + 1.0)
            else:
                res = self.k * 2.0 * (1.0 - q) ** 3
        return res

    @ti.func
    def grad_w(self, r, rn):
        q = rn / self.support_radius
        res = ti.Vector([0.0, 0.0, 0.0])
        if rn > 1e-9 and q <= 1.0:
            gq = r / (rn * self.support_radius)
            if q <= 0.5:
                res = self.kd * q * (3.0 * q - 2.0) * gq
            else:
                res = -self.kd * (1.0 - q) ** 2 * gq
        return res

    # ---------------------------------------------------------------- neighbour grid
    @ti.func
    def coord(self, p):
        o = ti.Vector(self.origin, dt=ti.f32)
        c = ti.cast(ti.floor((p - o) / self.support_radius), ti.i32)
        return ti.max(0, ti.min(ti.Vector(self.grid) - 1, c))

    @ti.func
    def lin(self, cx, cy, cz):
        return (cx * self.grid[1] + cy) * self.grid[2] + cz

    @ti.kernel
    def _bin(self):
        for c in self.count:
            self.count[c] = 0
        for i in range(self.n):
            c = self.coord(self.x[i])
            idx = self.lin(c[0], c[1], c[2])
            self.cell_of[i] = idx
            ti.atomic_add(self.count[idx], 1)

    @ti.kernel
    def _prepare_scan(self):
        for c in self.count:
            self.end[c] = self.count[c]
            self.count[c] = 0

    @ti.kernel
    def _scatter(self):
        for i in range(self.n):
            c = self.cell_of[i]
            start = 0
            if c > 0:
                start = self.end[c - 1]
            k = start + ti.atomic_add(self.count[c], 1)
            self.xb[k] = self.x[i]
            self.vb[k] = self.v[i]
            self.volb[k] = self.m_V[i]
            self.matb[k] = self.material[i]
            self.pidb[k] = self.pid[i]

    @ti.kernel
    def _order_cells(self):
        # _scatter fills each cell's slots in whatever order the atomics land; sort every cell by
        # particle id so the memory order, and with it every neighbour sum, is the same each run.
        for c in self.end:
            start = 0
            if c > 0:
                start = self.end[c - 1]
            for a in range(start + 1, self.end[c]):
                x, v, vol, mat, pid = self.xb[a], self.vb[a], self.volb[a], self.matb[a], self.pidb[a]
                b = a - 1
                while b >= start and self.pidb[b] > pid:
                    self.xb[b + 1] = self.xb[b]
                    self.vb[b + 1] = self.vb[b]
                    self.volb[b + 1] = self.volb[b]
                    self.matb[b + 1] = self.matb[b]
                    self.pidb[b + 1] = self.pidb[b]
                    b -= 1
                self.xb[b + 1] = x
                self.vb[b + 1] = v
                self.volb[b + 1] = vol
                self.matb[b + 1] = mat
                self.pidb[b + 1] = pid

    @ti.kernel
    def _swap(self):
        for i in range(self.n):
            self.x[i] = self.xb[i]
            self.v[i] = self.vb[i]
            self.m_V[i] = self.volb[i]
            self.material[i] = self.matb[i]
            self.pid[i] = self.pidb[i]

    @ti.func
    def _force_task(self, i, j, r, rn, ret: ti.template()):
        if self.material[j] == 2:
            ret += self.m_V[i] * self.m_V[j] * self.pressure[i] * self.grad_w(r, rn)

    @ti.kernel
    def _obstacle_force(self):
        self.force[None] = ti.Vector([0.0, 0.0, 0.0])
        for i in range(self.n):
            if self.material[i] == 1 and self.pressure[i] > 0:
                f = ti.Vector([0.0, 0.0, 0.0])
                self.neighbours(i, self._force_task, f)
                self.force[None] += f

    def obstacle_force(self):
        """Pressure force of the liquid on the obstacle (N), from the latest pressure field."""
        self._obstacle_force()
        return self.force[None].to_numpy()

    def sort(self):
        self._bin()
        self._prepare_scan()
        self.scan.run(self.end)
        self._scatter()
        self._order_cells()
        self._swap()

    @ti.func
    def neighbours(self, i, task: ti.template(), ret: ti.template()):
        c = self.coord(self.x[i])
        zlo = ti.max(c[2] - 1, 0)
        zhi = ti.min(c[2] + 1, self.grid[2] - 1)
        h2 = self.support_radius ** 2
        xi = self.x[i]
        for dx, dy in ti.static(ti.ndrange((-1, 2), (-1, 2))):
            cx, cy = c[0] + dx, c[1] + dy
            if 0 <= cx < self.grid[0] and 0 <= cy < self.grid[1]:
                a = self.lin(cx, cy, zlo)
                b = self.lin(cx, cy, zhi)
                start = 0
                if a > 0:
                    start = self.end[a - 1]
                for j in range(start, self.end[b]):
                    if j != i:
                        r = xi - self.x[j]
                        r2 = r.norm_sqr()
                        if r2 < h2:
                            task(i, j, r, ti.sqrt(r2), ret)

    # ---------------------------------------------------------------- shared physics
    @ti.func
    def _density_task(self, i, j, r, rn, ret: ti.template()):
        ret += self.m_V[j] * self.cubic_kernel(rn)

    @ti.func
    def _viscosity(self, i, j, r, rn):
        res = ti.Vector([0.0, 0.0, 0.0])
        if self.material[j] == 1:
            vr = (self.v[i] - self.v[j]).dot(r)
            res = 10.0 * self.nu * self.m_V[j] * RHO0 / self.density[j] * vr / (
                rn * rn + 0.01 * self.support_radius ** 2) * self.grad_w(r, rn)
        return res

    @ti.kernel
    def _wall_clamp(self):
        pad = self.clamp_pad[None]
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

    @ti.kernel
    def max_speed(self) -> ti.f32:
        self.vmax[None] = 0.0
        for i in range(self.n):
            if self.material[i] == 1:
                s = self.v[i].norm()
                if not (s < 1e30):
                    s = 1e30
                ti.atomic_max(self.vmax[None], s)
        return self.vmax[None]

    # ---------------------------------------------------------------- WCSPH
    @ti.kernel
    def _wc_density(self):
        for i in range(self.n):
            if self.material[i] == 1:
                rho = self.m_V[i] * self.cubic_kernel(0.0)
                self.neighbours(i, self._density_task, rho)
                rho = ti.max(rho * RHO0, RHO0)
                self.density[i] = rho
                self.pressure[i] = self.B * ((rho / RHO0) ** 7 - 1.0)

    @ti.func
    def _wc_force_task(self, i, j, r, rn, ret: ti.template()):
        dpi = self.pressure[i] / self.density[i] ** 2
        g = self.grad_w(r, rn)
        if self.material[j] == 1:
            ret += self._viscosity(i, j, r, rn)
            ret += -RHO0 * self.m_V[j] * (dpi + self.pressure[j] / self.density[j] ** 2) * g
        else:
            ret += -RHO0 * self.m_V[j] * (dpi + self.pressure[i] / RHO0 ** 2) * g

    @ti.kernel
    def _wc_forces(self):
        for i in range(self.n):
            if self.material[i] == 1:
                a = ti.Vector([0.0, 0.0, -9.81])
                self.neighbours(i, self._wc_force_task, a)
                self.acc[i] = a

    @ti.kernel
    def _advect(self, dt: ti.f32):
        for i in range(self.n):
            if self.material[i] == 1:
                self.v[i] += dt * self.acc[i]
                self.x[i] += dt * self.v[i]

    def wc_step(self, dt):
        self.sort()
        self._wc_density()
        self._wc_forces()
        self._advect(dt)
        self._wall_clamp()

    # ---------------------------------------------------------------- DFSPH
    @ti.func
    def _factor_task(self, i, j, r, rn, ret: ti.template()):
        vg = self.m_V[j] * self.grad_w(r, rn)
        ret[0] += self.m_V[j] * self.cubic_kernel(rn)
        ret[1] += vg[0]
        ret[2] += vg[1]
        ret[3] += vg[2]
        if self.material[j] == 1:
            ret[4] += vg.norm_sqr()
        ret[5] += 1.0

    @ti.kernel
    def _df_density_factor(self):
        for i in range(self.n):
            if self.material[i] == 1:
                acc = ti.Vector([self.m_V[i] * self.cubic_kernel(0.0), 0.0, 0.0, 0.0, 0.0, 0.0])
                self.neighbours(i, self._factor_task, acc)
                self.density[i] = acc[0]  # density ratio rho / rho0
                denom = acc[1] ** 2 + acc[2] ** 2 + acc[3] ** 2 + acc[4]
                self.factor[i] = 1.0 / denom if denom > 1e-6 else 0.0
                self.nn[i] = ti.cast(acc[5], ti.i32)
                self.ksum[i] = 0.0

    @ti.func
    def _div_task(self, i, j, r, rn, ret: ti.template()):
        vj = ti.Vector([0.0, 0.0, 0.0])
        if self.material[j] == 1:
            vj = self.v[j]
        ret += self.m_V[j] * (self.v[i] - vj).dot(self.grad_w(r, rn))

    @ti.kernel
    def _df_divergence_error(self, dt: ti.f32):
        self.err_acc[None] = 0
        for i in range(self.n):
            if self.material[i] == 1:
                div = 0.0
                self.neighbours(i, self._div_task, div)
                div = ti.max(div, 0.0)
                if self.nn[i] < 20:
                    div = 0.0
                self.kappa[i] = div * self.factor[i] / dt
                self.err_acc[None] += ti.cast(div * dt * ERR_SCALE, ti.i64)

    @ti.kernel
    def _df_density_error(self, dt: ti.f32):
        self.err_acc[None] = 0
        for i in range(self.n):
            if self.material[i] == 1:
                div = 0.0
                self.neighbours(i, self._div_task, div)
                err = ti.max(self.density[i] + dt * div, 1.0) - 1.0
                self.kappa[i] = err * self.factor[i] / (dt * dt)
                self.ksum[i] += self.kappa[i]
                self.err_acc[None] += ti.cast(err * ERR_SCALE, ti.i64)

    @ti.func
    def _kick_task(self, i, j, r, rn, ret: ti.template()):
        g = self.grad_w(r, rn)
        if self.material[j] == 1:
            ret -= self.m_V[j] * (self.kappa[i] + self.kappa[j]) * g
        else:
            ret -= self.m_V[j] * self.kappa[i] * g

    @ti.kernel
    def _df_kick_acc(self):
        for i in range(self.n):
            if self.material[i] == 1:
                dv = ti.Vector([0.0, 0.0, 0.0])
                self.neighbours(i, self._kick_task, dv)
                self.acc[i] = dv

    # ---------------------------------------------------------------- force record
    @ti.func
    def _rec_task(self, i, j, r, rn, ret: ti.template()):
        if self.material[j] != 1:
            # Reaction of the solid term of _kick_task: what this iteration takes from fluid i.
            f = ti.cast(RHO0 * self.m_V[i] * self.m_V[j] * self.kappa[i] * self.rec_dt[None]
                        * self.grad_w(r, rn), ti.f64)
            m = (ti.cast(self.x[j], ti.f64) - self.rec_origin[None]).cross(f)
            k = self.rec_slot[None]
            if self.material[j] == 2:
                self.imp[k] += f
                self.ang[k] += m
                self.obs_imp[self.pid[j] - self.nwater] += f
            else:
                self.imp[k + 2] += f
                self.ang[k + 2] += m

    @ti.kernel
    def _record_kick(self):
        for i in range(self.n):
            if self.material[i] == 1:
                unused = 0.0
                self.neighbours(i, self._rec_task, unused)

    @ti.kernel
    def _fluid_momenta(self):
        for k in range(3):
            self.mom[k] = ti.Vector([0.0, 0.0, 0.0], dt=ti.f64)
        for i in range(self.n):
            if self.material[i] == 1:
                m = ti.cast(RHO0 * self.m_V[i], ti.f64)
                arm = ti.cast(self.x[i], ti.f64) - self.rec_origin[None]
                p = m * ti.cast(self.v[i], ti.f64)
                self.mom[0] += p
                self.mom[1] += arm.cross(p)
                self.mom[2] += m * arm

    def fluid_momenta(self):
        """(3, 3): fluid momentum, angular momentum about moment_origin, first mass moment."""
        self._fluid_momenta()
        return self.mom.to_numpy()

    def start_recording(self):
        self.recording = True
        self.reset_record()

    def reset_record(self):
        self.imp.fill(0.0)
        self.ang.fill(0.0)
        self.obs_imp.fill(0.0)
        self.rec_clamp = np.zeros((2, 3))     # momentum, angular momentum added by the wall clamp
        self.rec_gravity = np.zeros((2, 3))   # impulse and angular impulse of gravity

    def read_record(self):
        return dict(imp=self.imp.to_numpy(), ang=self.ang.to_numpy(),
                    obs_imp=self.obs_imp.to_numpy()[:self.nobstacle],
                    clamp=self.rec_clamp.copy(), gravity=self.rec_gravity.copy())

    @ti.kernel
    def _df_apply(self, dt: ti.f32):
        for i in range(self.n):
            if self.material[i] == 1:
                self.v[i] += dt * self.acc[i]

    @ti.func
    def _visc_task(self, i, j, r, rn, ret: ti.template()):
        ret += self._viscosity(i, j, r, rn)

    @ti.kernel
    def _df_nonpressure(self):
        for i in range(self.n):
            if self.material[i] == 1:
                a = ti.Vector([0.0, 0.0, -9.81])
                self.neighbours(i, self._visc_task, a)
                self.acc[i] = a

    @ti.kernel
    def _df_density_for_viscosity(self):
        for i in range(self.n):
            if self.material[i] == 1:
                self.density[i] = ti.max(self.density[i], 1.0) * RHO0

    @ti.kernel
    def _df_density_back(self):
        for i in range(self.n):
            if self.material[i] == 1:
                self.density[i] = self.density[i] / RHO0

    @ti.kernel
    def _df_pressure(self):
        for i in range(self.n):
            if self.material[i] == 1:
                self.pressure[i] = RHO0 * self.ksum[i]

    @ti.kernel
    def _df_drift(self, dt: ti.f32):
        for i in range(self.n):
            if self.material[i] == 1:
                self.x[i] += dt * self.v[i]

    def _solve(self, error, tol, min_iter, dt, slot):
        it = 0
        while it < self.max_iter:
            error(dt)
            avg = self.err_acc[None] / ERR_SCALE / self.nwater
            if it >= min_iter and avg <= tol:
                break
            self._df_kick_acc()
            if self.recording:
                self.rec_slot[None] = slot
                self.rec_dt[None] = dt
                self._record_kick()
            self._df_apply(dt)
            it += 1
        self.iterations[slot] += it
        return it

    def df_step(self, dt):
        self.sort()
        if self.recording:
            # Gravity acts on the positions at the start of the step (in _df_nonpressure).
            mom = self.fluid_momenta()
            g = np.array([0.0, 0.0, -9.81])
            mass = RHO0 * self.volume * self.nwater
            self.rec_gravity[0] += dt * mass * g
            self.rec_gravity[1] += dt * np.cross(mom[2], g)
        self._df_density_factor()
        self._solve(self._df_divergence_error, self.divergence_tol, 1, dt, 0)
        self._df_density_for_viscosity()
        self._df_nonpressure()
        self._df_density_back()
        self._df_apply(dt)
        self._solve(self._df_density_error, self.density_tol, 2, dt, 1)
        self._df_pressure()
        self._df_drift(dt)
        if self.recording:
            before = self.fluid_momenta()[:2]
            self._wall_clamp()
            self.rec_clamp += self.fluid_momenta()[:2] - before
        else:
            self._wall_clamp()

    # ---------------------------------------------------------------- driver
    def substeps_per_ms(self):
        s = self.particle_diameter
        if self.scheme == "wcsph":
            estimate = 0.24 * s / (self.sound + math.sqrt(2 * 9.81 * 0.55))
        else:
            vmax = max(self.max_speed(), 1.0)
            estimate = min(self.cfl * s / vmax, 5e-4)
        return math.ceil(1e-3 / estimate - 1e-9)

    def advance_ms(self):
        k = self.substeps_per_ms()
        dt = 1e-3 / k
        step = self.wc_step if self.scheme == "wcsph" else self.df_step
        for _ in range(k):
            step(dt)
        self.steps += k
        self.time += 1e-3
        return k
