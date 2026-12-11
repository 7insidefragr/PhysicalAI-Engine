"""Turn a normalized scene spec into particle sets and a run plan (no Taichi needed)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import GeometryError, Mesh, load_shape
from .spec import SceneError, frame_count, issue

FLUID_CLEARANCE = 0.6  # minimum liquid-to-wall-particle distance, in particle spacings


@dataclass
class Inflow:
    id: str
    lo: np.ndarray
    hi: np.ndarray
    velocity: np.ndarray
    template: np.ndarray
    cell_volume: float
    period: float
    start: float
    end: float
    emissions: int
    first_layer_filled: bool = False


@dataclass
class SceneParticles:
    spec: dict
    spacing: float
    fluid: np.ndarray
    fluid_volume: np.ndarray
    solid: np.ndarray
    solid_group: np.ndarray
    body_ids: list
    inflows: list
    dt: float
    steps_per_frame: int
    speed_of_sound: float
    peak_speed: float
    effective_viscosity: float
    warnings: list = field(default_factory=list)
    # True for particles of single-layer (surface-sampled) bodies; only those use Akinci volumes.
    solid_single_layer: np.ndarray = None

    @property
    def reserve(self):
        return sum(len(f.template) * f.emissions for f in self.inflows)

    @property
    def total(self):
        return len(self.fluid) + len(self.solid) + self.reserve

    def plan(self):
        frames = frame_count(self.spec)
        steps = frames * self.steps_per_frame
        bodies = {}
        for k, ident in enumerate(self.body_ids):
            bodies[ident] = int(np.sum(self.solid_group == k))
        return dict(
            fluid_particles=int(len(self.fluid)),
            initial_fluid_volume_m3=round(float(self.fluid_volume.sum()), 9),
            boundary_particles=bodies,
            inflow_reserve_particles=int(self.reserve),
            total_particles=int(self.total),
            frames=frames, steps_per_frame=self.steps_per_frame, total_steps=steps, dt_s=self.dt,
            speed_of_sound_m_s=round(self.speed_of_sound, 4),
            effective_viscosity_m2_s=float(f"{self.effective_viscosity:.4g}"),
            estimated_peak_speed_m_s=round(self.peak_speed, 4),
            work_units=float(f"{(len(self.fluid) + self.reserve) * steps:.3g}"),
            runtime_hint=("work_units = liquid particles x steps. Measured: ~1e7 per minute on a 4-core CPU; "
                          "~2e8 per minute on an RTX 4080 SUPER for a 4k-particle case, more for larger cases. "
                          "Order of magnitude only."),
        )


def lattice_axes(lo, hi, origin, spacing):
    """Cell-centred lattice coordinates aligned with the global grid anchored at ``origin``."""
    axes = []
    for k in range(3):
        first = math.ceil((lo[k] - origin[k]) / spacing - 0.5 - 1e-9)
        last = math.floor((hi[k] - origin[k]) / spacing - 0.5 + 1e-9)
        axes.append(origin[k] + spacing * (np.arange(first, last + 1) + 0.5))
    return axes


def fitted_lattice(lo, hi, spacing):
    """Cell-centred points exactly filling a box (cells stretched to fit, as in ``solver.lattice``).

    Returns (points, cell volume). Filling the box exactly conserves the requested liquid volume.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    count = np.maximum(1, np.rint((hi - lo) / spacing).astype(int))
    cell = (hi - lo) / count
    axes = [lo[k] + cell[k] * (np.arange(count[k]) + 0.5) for k in range(3)]
    return grid_points(axes), float(cell.prod())


def grid_points(axes):
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def erode(mask, layers):
    """Binary erosion with a 3x3x3 cube, ``layers`` times. Outside the array counts as empty."""
    out = mask.copy()
    for _ in range(layers):
        padded = np.pad(out, 1, constant_values=False)
        acc = np.ones_like(out)
        n0, n1, n2 = out.shape
        for dx in range(3):
            for dy in range(3):
                for dz in range(3):
                    acc &= padded[dx:dx + n0, dy:dy + n1, dz:dz + n2]
        out = acc
    return out


def sample_body(shape, body, path, origin, spacing, lo, hi, warnings, budget):
    margin = 4 * spacing
    blo = np.maximum(shape.bounds[0], lo - margin)
    bhi = np.minimum(shape.bounds[1], hi + margin)
    if np.any(blo > bhi):
        raise SceneError([issue(path, "geometry_outside_domain",
                                f"Body \"{body['id']}\" spans {shape.bounds[0].round(4).tolist()} to "
                                f"{shape.bounds[1].round(4).tolist()} m, which does not touch the domain",
                                "Check the unit (CAD files are usually mm) and the transform.translate.")])
    mode = body["sampling"]
    if mode == "auto":
        mode = "solid" if shape.closed else "surface"
    if mode == "solid" and not shape.closed:
        raise SceneError([issue(f"{path}/sampling", "mesh_not_watertight",
                                f"Body \"{body['id']}\" mesh has {shape.open_edges} open/non-manifold edges, so its "
                                "inside is undefined", "Repair/close the mesh in CAD, or set \"sampling\": "
                                "\"surface\" if it is a thin sheet (e.g. an open tank exported as surfaces).")])
    if mode == "surface":
        if not isinstance(shape, Mesh):
            mode = "solid"
        else:
            points = shape.surface(spacing)
            keep = np.all((points >= lo - margin) & (points <= hi + margin), axis=1)
            warnings.append(issue(f"{path}/sampling", "single_layer_wall",
                                  f"Body \"{body['id']}\" uses a single particle layer (surface sampling); fast "
                                  "impacts can leak through", "Prefer a watertight solid mesh with wall thickness "
                                  ">= 3 particle spacings.", "warning"))
            return points[keep], True
    axes = lattice_axes(blo - spacing, bhi + spacing, origin, spacing)
    shape_n = tuple(len(a) for a in axes)
    if math.prod(shape_n) > 4 * budget:
        raise SceneError([issue(path, "too_many_particles",
                                f"Body \"{body['id']}\" needs a {math.prod(shape_n):.3g}-cell voxel lattice at "
                                f"particle_spacing {spacing} m, above 4 x max_particles",
                                "Increase particle_spacing, crop the body to the domain, or raise max_particles.")])
    if 0 in shape_n:
        inside = np.zeros(shape_n, bool)
    else:
        inside = shape.inside(grid_points(axes)).reshape(shape_n)
    shell = inside & ~erode(inside, body["wall_layers"])
    points = grid_points(axes)[shell.ravel()]
    if not len(points):
        raise SceneError([issue(path, "body_too_thin",
                                f"Body \"{body['id']}\" contains no lattice point at particle_spacing {spacing} m "
                                "(it is thinner than one spacing, or not closed)",
                                "Reduce particle_spacing below a third of the body's thinnest wall, or thicken it.")])
    thinnest = min(shape.bounds[1] - shape.bounds[0])
    if thinnest < 2 * spacing:
        warnings.append(issue(path, "body_under_resolved",
                              f"Body \"{body['id']}\" is only {thinnest:.4g} m thick, under 2 particle spacings",
                              "Its shape will be blocky and may leak. Use a finer particle_spacing.", "warning"))
    return points, False


def region_points(region, base, spacing, lo, hi, path):
    """Liquid particles for one region: a lattice fitted to the region's box, clipped to the domain."""
    if region["type"] == "box":
        a, b = np.asarray(region["min"], float), np.asarray(region["max"], float)
        shape = None
    elif region["type"] == "fill_level":
        a = np.r_[region.get("xy_min", lo[:2]), region.get("z_min", lo[2])].astype(float)
        b = np.r_[region.get("xy_max", hi[:2]), region["level"]].astype(float)
        shape = None
    else:
        try:
            shape = load_shape(region["shape"], base, spacing, name=f"fluid region {path}")
        except GeometryError as error:
            raise SceneError([issue(f"{path}/shape", error.code, error.message, error.hint)]) from None
        if not shape.closed:
            raise SceneError([issue(f"{path}/shape", "mesh_not_watertight",
                                    f"Fluid volume mesh has {shape.open_edges} open edges, so its inside is undefined",
                                    "Liquid volumes must be closed solids. Close the mesh in CAD, or use fill_level.")])
        a, b = shape.bounds[0].copy(), shape.bounds[1].copy()
        if "level" in region:
            b[2] = min(b[2], region["level"])
    a, b = np.maximum(a, lo), np.minimum(b, hi)
    if np.any(b - a < 0.5 * spacing):
        return np.zeros((0, 3)), 0.0
    points, cell = fitted_lattice(a, b, spacing)
    if shape is not None:
        points = points[shape.inside(points)]
    return points, cell


DOMAIN_LAYERS = 3


def domain_wall_points(spec, s):
    """Boundary particle slabs just outside each slip face of the domain, keyed by face name."""
    lo, hi = np.asarray(spec["domain"]["min"], float), np.asarray(spec["domain"]["max"], float)
    walls = spec["domain"]["walls"]
    depth = DOMAIN_LAYERS * s
    ext_lo = np.array([lo[k] - (depth if walls["xyz"[k] + "_min"] == "slip" else 0) for k in range(3)])
    ext_hi = np.array([hi[k] + (depth if walls["xyz"[k] + "_max"] == "slip" else 0) for k in range(3)])
    faces = []
    for k, axis in enumerate("xyz"):
        for side in ("min", "max"):
            if walls[f"{axis}_{side}"] != "slip":
                continue
            a, b = ext_lo.copy(), ext_hi.copy()
            if side == "min":
                a[k], b[k] = lo[k] - depth, lo[k]
            else:
                a[k], b[k] = hi[k], hi[k] + depth
            faces.append((f"domain.{axis}_{side}", fitted_lattice(a, b, s)[0]))
    return faces


def build(spec, base):
    """Generate all particles. Raises SceneError with structured issues on any problem."""
    from scipy.spatial import cKDTree

    sim = spec["simulation"]
    s = float(sim["particle_spacing"])
    lo, hi = np.asarray(spec["domain"]["min"], float), np.asarray(spec["domain"]["max"], float)
    warnings = []
    estimate = float(np.prod((hi - lo) / s))
    if estimate > 4 * sim["max_particles"]:
        raise SceneError([issue("/simulation/particle_spacing", "too_many_particles",
                                f"The domain holds {estimate:.3g} particle cells at this spacing",
                                "Increase particle_spacing or shrink the domain.")])
    shapes, solids, groups, ids, surface = [], [], [], [], []
    for k, body in enumerate(spec["geometry"]):
        path = f"/geometry/{k}"
        try:
            shape = load_shape(body["shape"], base, s, name=body["id"])
        except GeometryError as error:
            raise SceneError([issue(f"{path}/shape", error.code, error.message, error.hint)]) from None
        pts, single_layer = sample_body(shape, body, path, lo, s, lo, hi, warnings, sim["max_particles"])
        shapes.append(shape)
        solids.append(pts)
        surface.append(np.full(len(pts), single_layer))
        groups.append(np.full(len(pts), k, np.int32))
        ids.append(body["id"])
    if spec["domain"].get("wall_particles", True):
        from scipy.spatial import cKDTree as _Tree
        placed = None
        for name, pts in domain_wall_points(spec, s):
            if placed is not None and len(placed):  # corners/edges are shared by two or three slabs
                gap = _Tree(placed).query(pts, k=1, distance_upper_bound=0.5 * s)[0]
                pts = pts[~np.isfinite(gap)]
            placed = pts if placed is None else np.vstack([placed, pts])
            solids.append(pts)
            surface.append(np.zeros(len(pts), bool))
            groups.append(np.full(len(pts), len(ids), np.int32))
            ids.append(name)
    solid = np.vstack(solids) if solids else np.zeros((0, 3))
    group = np.concatenate(groups) if groups else np.zeros(0, np.int32)
    single_layer = np.concatenate(surface) if surface else np.zeros(0, bool)

    fluid, fluid_volume = np.zeros((0, 3)), np.zeros(0)
    for k, region in enumerate(spec["fluid"]["regions"]):
        pts, cell = region_points(region, base, s, lo, hi, f"/fluid/regions/{k}")
        if not len(pts):
            raise SceneError([issue(f"/fluid/regions/{k}", "empty_region",
                                    "This fluid region contains no particle (it is outside the domain or thinner than "
                                    "one particle_spacing)", "Check its coordinates against the domain and spacing.")])
        if len(fluid):  # merge overlapping regions without stacking particles
            gap = cKDTree(fluid).query(pts, k=1, distance_upper_bound=0.5 * s)[0]
            pts = pts[~np.isfinite(gap)]
        fluid = np.vstack([fluid, pts])
        fluid_volume = np.r_[fluid_volume, np.full(len(pts), cell)]

    def free_space(points):
        keep = np.ones(len(points), bool)
        for shape in shapes:
            if shape.closed:
                keep &= ~shape.inside(points)
        if len(solid):
            near = cKDTree(solid).query(points, k=1, distance_upper_bound=FLUID_CLEARANCE * s)[0]
            keep &= ~np.isfinite(near)
        return keep

    before = len(fluid)
    if len(fluid):
        keep = free_space(fluid)
        fluid, fluid_volume = fluid[keep], fluid_volume[keep]
    if not len(fluid) and not spec["inflows"]:
        raise SceneError([issue("/fluid/regions", "no_fluid",
                                f"All {before} liquid particles fall inside solid geometry",
                                "The liquid region overlaps the bodies. Use inspect_geometry to read the body bounds "
                                "and move the region into free space.")])
    if before and len(fluid) < 0.5 * before:
        warnings.append(issue("/fluid/regions", "fluid_mostly_inside_solids",
                              f"{before - len(fluid)} of {before} liquid particles overlapped solid bodies and were "
                              "removed", "Check that the liquid region and the geometry positions are what you "
                              "intended.", "warning"))

    inflows = []
    for k, f in enumerate(spec["inflows"]):
        axis, sign = "xyz".index(f["direction"][1]), (1.0 if f["direction"][0] == "+" else -1.0)
        a, b = np.asarray(f["min"], float), np.asarray(f["max"], float)
        face_lo, face_hi = a.copy(), b.copy()
        upstream = a[axis] if sign > 0 else b[axis]
        face_lo[axis], face_hi[axis] = upstream, upstream + sign * s
        face_lo, face_hi = np.minimum(face_lo, face_hi), np.maximum(face_lo, face_hi)
        template, cell = fitted_lattice(face_lo, face_hi, s)
        template = template[free_space(template)] if len(template) else template
        if not len(template):
            raise SceneError([issue(f"/inflows/{k}", "inflow_blocked",
                                    "The inlet face has no free lattice point (too small or inside a solid)",
                                    "Make the inlet cross-section at least 2 particle spacings wide and keep it "
                                    "clear of geometry.")])
        velocity = np.zeros(3)
        velocity[axis] = sign * f["speed"]
        period = s / f["speed"]
        emissions = int(math.floor((f["end"] - f["start"]) / period)) + 1
        # If the initial liquid already occupies the first emission layer, skip that emission so
        # particles are not stacked on top of each other (an artificial pressure spike).
        filled = False
        if f["start"] <= 0 and len(fluid):
            gap = cKDTree(fluid).query(template, k=1, distance_upper_bound=0.5 * s)[0]
            filled = bool(np.mean(np.isfinite(gap)) > 0.5)
        inflows.append(Inflow(f["id"], a, b, velocity, template, cell, period, f["start"], f["end"], emissions,
                              filled))

    g = float(np.linalg.norm(spec["gravity"]))
    column = float(np.ptp(fluid[:, 2]) + s) if len(fluid) else 0.0
    peak = max([math.sqrt(2 * g * max(column, s)), float(np.linalg.norm(spec["fluid"]["initial_velocity"])), 0.1]
               + [f["speed"] for f in spec["inflows"]])
    c = spec["fluid"]["material"].get("speed_of_sound") or 10 * peak
    if c < 5 * peak:
        warnings.append(issue("/fluid/material/speed_of_sound", "speed_of_sound_low",
                              f"speed_of_sound {c} m/s is below 5x the estimated peak speed {peak:.3g} m/s; "
                              "density errors will exceed ~4%", f"Use at least {10 * peak:.3g} m/s or omit it.",
                              "warning"))
    dt_max = sim["cfl"] * s / (c + peak)
    # Monaghan alpha maps onto the solver's laminar term as nu = alpha * h * c / (2 (d + 2)), h = support radius.
    nu = spec["fluid"]["material"]["kinematic_viscosity"] + sim["artificial_viscosity"] * 2 * s * c / 10
    if nu > 0:
        dt_max = min(dt_max, 0.125 * (2 * s) ** 2 / nu)
    per_frame = max(1, math.ceil(sim["output_interval"] / dt_max - 1e-9))
    built = SceneParticles(spec, s, fluid, fluid_volume, solid, group, ids, inflows, sim["output_interval"] / per_frame,
                           per_frame, float(c), float(peak), float(nu), warnings, single_layer)
    if built.total > sim["max_particles"]:
        raise SceneError([issue("/simulation/max_particles", "too_many_particles",
                                f"The scene needs {built.total} particles (fluid {len(fluid)}, solid {len(solid)}, "
                                f"inflow reserve {built.reserve}), above max_particles {sim['max_particles']}",
                                "Increase particle_spacing (count scales with 1/spacing^3), shrink the domain or "
                                "inflow duration, or raise max_particles if the GPU has memory.")])
    return built
