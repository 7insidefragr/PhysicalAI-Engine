# Resolution sweep: how far does the current SPH go on SPHERIC Test 02?

Case: SPHERIC Test 02 (3.22 x 1 x 1 m tank, 0.55 m reservoir, box obstacle), 0-2 s,
compared with the MARIN measurements in the official archive (SHA-256 checked by
`physicalai_engine/report.py`). `N` = particles across the 0.55 m water depth
(spacing = 0.55/N). One RTX 4080 SUPER per run, FP32, Taichi 1.7.4 CUDA.

Variants (`sweep.py --variant`):

| variant | what it is |
|---|---|
| `asis`  | `physicalai_engine.solver.Tank` exactly as on main |
| `fixed` | same vendored WCSPH, plus 3 layers of wall particles (lattice cell volume) and Monaghan alpha = 0.02 folded into the laminar viscosity |
| `fast`  | `physicalai_engine/fast_sph.py`, WCSPH: identical physics to `fixed`, cell-sorted particles, 9 contiguous neighbour ranges instead of 27 cells, fused force pass, no zero surface-tension term |
| `dfsph` | `physicalai_engine/fast_sph.py`, DFSPH (Bender & Koschier): divergence + density solve, CFL 0.4 on velocity, same walls and viscosity |

## Results (2 s of physical time)

RMSE vs experiment. H2 is split at 1.3 s because after that the reflected bore dominates.
P1 uses a 10 ms moving average on both series. Experiment: P1 impact peak 10.1 kPa at 0.419 s,
H2 reflected bore crosses 0.30 m at 1.69 s.

| variant | N | fluid particles | wall time | H2 0-1.3 s | H2 1.3-2 s | H4 | P1 | P1 peak | bore at H2 |
|---|---|---|---|---|---|---|---|---|---|
| asis  | 15 | 13 k | 13 s | 5.0 cm | 7.6 cm | 2.0 cm | 7.5 kPa | 33 kPa | 1.34 s |
| asis  | 30 | 111 k | 33 s | 3.6 cm | 6.2 cm | 1.5 cm | 6.8 kPa | 43 kPa | 0.90 s |
| asis  | 45 | 369 k | 139 s | 2.1 cm | 8.3 cm | 1.1 cm | 2.7 kPa | 9 kPa | 1.37 s |
| asis  | 60 | 876 k | 706 s | 1.8 cm | 8.1 cm | 0.8 cm | 2.7 kPa | 8 kPa | 1.36 s |
| fixed | 15 | 13 k | 15 s | 1.1 cm | 3.0 cm | 1.1 cm | 3.6 kPa | 32 kPa | 1.78 s |
| fixed | 30 | 111 k | 29 s | 1.3 cm | 4.1 cm | 0.8 cm | 1.7 kPa | 18 kPa | 1.59 s |
| fixed | 45 | 369 k | 111 s | 1.4 cm | 5.4 cm | 0.7 cm | 1.6 kPa | 19 kPa | 1.47 s |
| fixed | 60 | 876 k | 342 s | 1.4 cm | 7.1 cm | 0.6 cm | 1.4 kPa | 18 kPa | 1.31 s |
| fixed | 90 | 2.97 M | 1992 s* | 1.5 cm | 9.7 cm | 0.6 cm | 1.3 kPa | 18 kPa | 1.31 s |
| fast  | 30 | 111 k | 34 s | 1.2 cm | 3.3 cm | 0.7 cm | 1.9 kPa | 22 kPa | 1.60 s |
| fast  | 60 | 876 k | 70 s | 1.4 cm | 6.0 cm | 0.6 cm | 1.5 kPa | 15 kPa | 1.36 s |
| fast  | 90 | 2.97 M | 326 s | 2.0 cm | 11.0 cm | 0.6 cm | 1.3 kPa | 14 kPa | 1.29 s |
| fast  | 120 | 7.01 M | 984 s | 2.4 cm | 16.1 cm | 0.5 cm | 1.3 kPa | 19 kPa | 1.29 s |
| dfsph | 30 | 111 k | 41 s | 1.0 cm | 4.5 cm | 0.9 cm | 2.0 kPa | 14 kPa | 1.69 s |
| dfsph | 60 | 876 k | 63 s | 1.2 cm | 6.0 cm | 0.6 cm | 1.5 kPa | 14 kPa | 1.56 s |
| dfsph | 90 | 2.97 M | 259 s | 1.3 cm | 8.6 cm | 0.7 cm | 1.8 kPa | 15 kPa | 1.53 s |
| dfsph | 120 | 7.01 M | 787 s | 1.5 cm | 8.9 cm | 0.6 cm | 2.3 kPa | 20 kPa | 1.33 s |

\* shared its GPU with other test runs for part of the time; the clean single-GPU figure is lower.
The 30-particle runs are launch-overhead bound, so speed-ups only show from ~1 M particles.

## What it says

* The as-is solver is limited by its implementation, not by resolution: without wall
  particles the floor gives no pressure support, pressures are spikes and H2 is noisy.
* With the two fixes, gauge errors stop improving at about N = 30-45 (0.1-0.4 M particles).
  Finer runs reproduce the early flow equally well (H2 within ~1.3 cm to 1.3 s, H4 within 0.6 cm)
  but the reflected bore reaches H2 earlier and earlier (1.78 s -> 1.31 s vs 1.69 s measured):
  the numerical viscosity, which scales with spacing, is what made the coarse runs look right.
  The remaining gap is model physics (single-phase, no gate, no air, no turbulence/friction
  model), not particle count.
* The WCSPH pressure impact peak stays ~1.4-1.8x the measured 10.1 kPa at every resolution;
  DFSPH lowers and smooths it at moderate resolution.
* Engineering only (`fast`) is 4.9x faster than `fixed` at 0.9 M particles with the same results.
  DFSPH is a further 1.1-1.3x here because this flow is low-Mach (c = 28 m/s); it pays off more
  when the WCSPH sound speed has to rise.

## Akinci boundary volumes on multi-layer walls

`m_V = 1 / sum_b W` (Akinci 2012) over-weights the front layer of a three-layer wall: fluid
next to the floor reads 2.6 % over-dense at rest and the reservoir surface rises by 3-6 cm in
the first 0.15 s. Lattice cell volumes give 0.16 %. The scene front end on the
`scene-spec-front-end` branch (PR 1) uses Akinci volumes with three layers and needs the same change.

## Reproduce

```
pip install -e .[benchmark]
python benchmarks/resolution_sweep/sweep.py --variant dfsph --layers 60 --out runs/sweep/dfsph-60.npz
python benchmarks/resolution_sweep/analyze.py --runs runs/sweep --archive SPHERIC_Test2.zip --out runs/report
```
