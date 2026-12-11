# Scene spec authoring guide (for LLM agents)

You turn a user's description of a water problem, plus any CAD files they give you, into a
**scene spec** (JSON, schema `scene-v1`), check it with `validate_scene`, and run it with
`run_scene`. The user does not write the spec. You do. Be explicit, never guess silently: put
every assumption in the spec's `description` field and tell the user.

## Workflow

1. **Read the request.** Identify: container/tank, obstacles, where the water starts, how it moves
   (dam break, inflow, sloshing), how long, and what the user wants to know.
2. **Inspect every CAD file** with `inspect_geometry` before using it. Read `bounds_m`, `size_m`,
   `closed` and any `unit_hint`. Most CAD exports are **millimetres**: set `"unit": "mm"`.
3. **Choose a frame.** z is up, gravity `[0, 0, -9.81]`. Put the tank floor at z = 0 when you can.
   Use `transform.translate` (metres, applied after unit conversion) to place parts.
4. **Write the spec** (template below). Use only fields in the schema; unknown fields are errors.
5. **`validate_scene`** and fix every error at its `path`. Each error has a `hint`. Read the `plan`:
   `total_particles`, `total_steps`, `work_units` and `runtime_hint`. If the estimate is longer than the
   user expects, coarsen `particle_spacing` or shorten `duration`, or tell the user how long it will take.
6. **`run_scene`** into a new `output_dir`. Report summaries and give the user `results.json`.

## Conventions

| Thing | Rule |
|---|---|
| Units | SI: metres, seconds, kg/m^3, Pa, N. No unit strings inside numbers. |
| Axes | z up. x, y horizontal. Right-handed. |
| `level` | Absolute z of the still water surface, **not** a depth. Depth 0.4 m on a floor at z = 0.1 means `level: 0.5`. |
| Vectors | `[x, y, z]`, or `[x, y]` for `xy_min`, `xy_max`, height-map corners. |
| Paths | Relative to the scene file folder (or `base_dir` for an inline scene). |
| ids | Letter first, then letters, digits, `_ . -`. Unique across geometry, inflows and outputs. |

## Mapping words to fields

| User says | Spec |
|---|---|
| "rectangular tank L x W x H" | `domain` = the tank: `min [0,0,0]`, `max [L,W,H_domain]`. No tank geometry needed. Make `H_domain` at least 1.5x the water height, more for violent impacts. |
| "tank from this STL/STEP" | `geometry[]` entry, `role: "container"`. Keep `domain` slightly larger than the tank bounds. If the mesh is an open sheet (not closed) use `sampling: "surface"`; a closed solid with wall thickness is better. Fill water with `fill_level` + `xy_min/xy_max` inside the tank, or with `type: "shape"` from a cavity mesh. |
| "obstacle / pillar / baffle / pier" | `geometry[]` entry, `role: "obstacle"`, from a mesh or a `box` / `cylinder` primitive. |
| "filled to 0.3 m" | `fluid.regions: [{"type": "fill_level", "level": 0.3}]` (+ xy bounds if only part of the tank). |
| "water column / dam of a x b x h at the end" | `{"type": "box", "min": [...], "max": [...]}` or `fill_level` with `xy_min/xy_max`. |
| "water flows in at 0.5 m/s" | `inflows[]`: a box at least 3 spacings long in the flow direction, `direction` like `"+x"`, `speed`. Open the downstream face: `domain.walls.x_max: "open"`. |
| "flow rate Q m^3/s through an inlet of area A" | `speed = Q / A`. |
| "outlet / overflow / free outfall" | Set that domain face to `"open"`. |
| "water level at a point" | `outputs.wave_gauges[]` with x, y. |
| "pressure on the wall / sensor" | `outputs.pressure_probes[]`, position on the wet side within one spacing of the face. |
| "impact force / load on the obstacle/wall" | `outputs.forces[]` with the geometry id, or a domain face id such as `"domain.x_min"`. |
| "free surface / animation / shape of the water" | `outputs.free_surface.particles: true` and/or `height_map`. |
| "seawater" | `density: 1025`. "oil": ask for density and viscosity. |

## Choosing `particle_spacing`

* It sets accuracy and cost. Particle count scales as 1/spacing^3, run time about 1/spacing^4.
* Resolve the thinnest important thing (water depth, obstacle width, gap) with **at least 3-5
  particles**. Water depth 0.15 m => spacing <= 0.03-0.05 m.
* Typical: 1-5 m tanks 0.01-0.05 m. Start coarse to check the setup, then refine.
* Solid parts must be at least ~2 spacings thick or validation warns/errors.

## Template

```json
{
  "spec_version": "1.0",
  "name": "short case name",
  "description": "What the user asked + every assumption you made.",
  "domain": {"min": [0, 0, 0], "max": [2.0, 1.0, 1.0], "walls": {"x_max": "slip"}},
  "geometry": [
    {"id": "tank", "role": "container",
     "shape": {"type": "mesh", "path": "tank.step", "unit": "mm", "transform": {"translate": [0, 0, 0]}}},
    {"id": "pillar", "role": "obstacle",
     "shape": {"type": "cylinder", "base_center": [1.2, 0.5, 0], "radius": 0.05, "height": 0.6}}
  ],
  "fluid": {
    "material": {"density": 1000, "kinematic_viscosity": 1e-6},
    "regions": [{"type": "fill_level", "level": 0.4, "xy_min": [0.05, 0.05], "xy_max": [0.6, 0.95]}]
  },
  "simulation": {"duration": 2.0, "output_interval": 0.02, "particle_spacing": 0.02},
  "outputs": {
    "wave_gauges": [{"id": "G1", "x": 1.0, "y": 0.5}],
    "pressure_probes": [{"id": "P1", "position": [1.14, 0.5, 0.05]}],
    "forces": [{"id": "pillar_load", "geometry": "pillar"}],
    "free_surface": {"height_map": {"resolution": 0.04}}
  }
}
```

## Results

`run_scene` returns summaries; `results.json` holds every series, aligned with `time_s`:

* `wave_gauges.<id>.elevation_m` (world z of the free surface) and `depth_m` (above `domain.min z`); 0 depth = dry.
* `pressure_probes.<id>.pressure_pa`: gauge pressure. WCSPH pressure is noisy, about ±10-20 % of
  hydrostatic at rest and more in impacts: report peaks/impulses with that caveat.
* `forces.<id>.force_n` `[Fx, Fy, Fz]` per frame (mean over the output interval) and `magnitude_n`.
  Includes hydrostatic load: the floor (`domain.z_min`) carries the water's weight as negative `Fz`, and a wall
  at `x_min` is pushed toward -x. Frame 0 is 0 because no step has run yet.
* `fluid_volume_m3`: drops when liquid leaves through open faces; a drop with no open face means a leak.
* `files.height_map` (NPZ: `time`, `x`, `y`, `elevation[t, y, x]`, `depth`) and
  `files.free_surface_particles` (NPZ: `time`, `position_00000` ... per frame, metres).

## Error codes you will meet

| code | Meaning, fix |
|---|---|
| `unknown_field`, `missing_field`, `wrong_type`, `invalid_value`, `unknown_type` | Schema problems. The hint lists allowed names/values. |
| `file_not_found`, `unsupported_format`, `stl_unreadable`, `cad_backend_missing` | Geometry file issues. STEP/IGES need `pip install gmsh`; otherwise ask for STL. |
| `geometry_outside_domain` | Usually a wrong `unit` (mm vs m) or translate. Re-run `inspect_geometry`. |
| `mesh_not_watertight` | Mesh has holes. Use `sampling: "surface"` for sheets, or ask for a closed solid. |
| `body_too_thin`, `body_under_resolved` | Part thinner than the resolution. Refine `particle_spacing`. |
| `empty_region`, `no_fluid`, `fluid_mostly_inside_solids` | Water region outside the domain or overlapping solids. |
| `duration_not_multiple` | Make `duration` a multiple of `output_interval` (hint gives a value). |
| `too_many_particles`, `grid_too_large` | Coarsen spacing or shrink domain. |
| `simulation_unstable` | Run blew up: lower `cfl` to 0.15, raise `artificial_viscosity` to 0.05, or refine spacing. |

## Limits of v1 (tell the user when relevant)

* One liquid, no air phase, no moving or floating bodies, no turbulence model.
* Rigid walls are free-slip (no wall friction).
* Inflow directions are axis-aligned.
* The solver is a weakly compressible SPH with Monaghan artificial viscosity; quantitative
  accuracy has been checked on one benchmark (SPHERIC Test 02 dam break) only.
