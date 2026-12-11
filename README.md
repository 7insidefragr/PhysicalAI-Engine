**English** | [简体中文](README.zh-CN.md)

# PhysicalAI-Engine

**A GPU WCSPH solver with a learned output correction for free-surface prediction.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9–3.12](https://img.shields.io/badge/python-3.9--3.12-blue.svg)](pyproject.toml)
[![Benchmark: SPHERIC Test 02](https://img.shields.io/badge/benchmark-SPHERIC%20Test%2002-informational.svg)](https://www.spheric-sph.org/tests/test-02)

Status: `v0.2` — single benchmark, single geometry, held-out depth interpolation. See [Limitations](#limitations).

## Describe a scene from CAD, let an agent drive it

A versioned JSON scene spec takes STL/OBJ/STEP geometry, the initial water, inflows, outlets and the outputs you want (wave gauges, pressure probes, forces on bodies or walls, free surface). An LLM agent writes the spec through four tools (`get_scene_guide`, `inspect_geometry`, `validate_scene`, `run_scene`), available as function-calling definitions or an MCP server. Validation returns each error with its JSON path and a fix. [Schema, agent guide, examples and checks](examples/scenes/README.md)

## AI-selected solver benchmark

On a 0.52 m staggered-baffle case, Cosmos proposed changing fluid spacing from 36.67 to 30 mm. Four paired comparisons against independent numerical references improved spatial IoU by 0.082–0.125. The trial passed the budget, while the model predicted the wrong direction for regional water volume. [Experiment, trajectories and replay instructions](benchmarks/ai-iteration/staggered-052/)

Approved cases can run their solver configuration directly after offline selection. [Physical forecast audit and fixed 30 mm policy comparison](benchmarks/ai-iteration/policy-trial/)

## Run a new water depth or calibrate the splash

A case configuration runs the frozen solver and 3-D correction, exports the predicted liquid volume and reports which checks have evidence. The offline calibration command tests shared surface thresholds on development and regression trajectories before considering an independent depth. In the first 13-frame impact window, both CPU and CUDA reconstructions covered more of the visible plume at low thresholds. Four experimental frames left droplet separation unresolved, so the program kept 0.50. [Commands, published inputs and results](benchmarks/test02/calibration/README.md) · [Machine decision](benchmarks/test02/calibration/results/offline/decision.json)

## Replay the impact in 3-D

[![Coarse SPH, coarse with learned volumetric correction, and fine SPH at the same physical time](benchmarks/test02/splash/impact.png)](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4)

The centre panel reconstructs a 3-D liquid occupancy field from the same particles as the left. In the held-out CUDA run, whole-tank overlap with fine SPH rises from 0.8473 to 0.8632. Around the obstacle during impact (0.50–0.80 s), it falls from 0.1260 to 0.1229. The particle archive, checkpoint and replay CLI let you examine both results. [Videos, per-frame scores and reproduction instructions](benchmarks/test02/splash/README.md)

![SPHERIC Test 02 water level at H2 and H4: experiment, coarse, fine, corrected](benchmarks/test02/water-level.png)

---

## Results

3D dam break, SPHERIC Test 02. 2 s physical time, 25 ms output interval, 81 frames, two gauges (H2 downstream, H4 in the reservoir). Median of 3 independent runs per method on one RTX 4080 SUPER.

| Method | Particles | Wall time | H2 RMSE | H4 RMSE | Pooled RMSE |
|---|---:|---:|---:|---:|---:|
| Coarse SPH, 55 mm | 3,960 | 5.27 s | 8.21 cm | 2.41 cm | 6.05 cm |
| Coarse SPH + correction | 3,960 | 5.50 s | 5.84 cm | 2.31 cm | 4.42 cm |
| Cost control, 53 mm | 4,370 | 6.25 s | 7.55 cm | 2.47 cm | 5.71 cm |
| Fine SPH, 36.67 mm | 13,365 | 8.45 s | 5.01 cm | 1.85 cm | 3.78 cm |

Reading the table:

- The correction costs **+0.23 s** and cuts pooled RMSE by **27%**.
- It dominates the 53 mm cost control: **0.75 s** faster and **1.29 cm** more accurate.
- Fine SPH stays **0.64 cm** more accurate for **+2.95 s**. A real tradeoff, not a clean win.

Raw per-run data: [`repeats.csv`](benchmarks/test02/repeats.csv) · [`metrics.json`](benchmarks/test02/metrics.json) · [`simulated.csv`](benchmarks/test02/simulated.csv) · protocol in [`METHOD.md`](benchmarks/test02/METHOD.md)

![Error vs. wall time across methods and repeats](benchmarks/test02/error-time.png)

---

## Install

Python 3.9–3.12. The CUDA backend needs an NVIDIA GPU; the CPU backend works without one.

```bash
git clone https://github.com/7insidefragr/PhysicalAI-Engine.git
cd PhysicalAI-Engine
python -m pip install ".[benchmark]"
```

Dependencies are declared in [`pyproject.toml`](pyproject.toml). The `benchmark` extra adds `matplotlib` and `xlrd` for plotting and for reading the SPHERIC workbook.

## Quickstart

```bash
python -m physicalai_engine.run --backend cuda --model models/test02.json --out runs/prediction.npz
```

```python
import numpy as np

with np.load("runs/prediction.npz") as run:
    print(run["time"][-1])          # physical time, s
    print(run["water_level"][-1])   # H2, H4, m
```

| Flag | Default | Notes |
|---|---|---|
| `--backend` | `cpu` | `cpu` or `cuda` |
| `--spacing` | `0.055` | Particle spacing, m. Range 0.01–0.10 |
| `--height` | `0.55` | Reservoir fill height, m. Range 0.1–0.9 |
| `--duration` | `2.0` | Physical time, s |
| `--interval` | `0.025` | Output interval, s |
| `--model` | off | JSON checkpoint. Omit for plain kernel reconstruction |
| `--training` | off | Sample all 35 training probes instead of the 2 gauges |

The checkpoint declares the spacing it was trained for; a mismatch raises an error rather than silently degrading.

## Reproduce

```bash
python benchmarks/reproduce.py --backend cuda
```

The script integrates independent coarse/fine pairs at 0.44 m and 0.66 m, refits the correction, reruns the 0.55 m held-out case three times, and verifies the SHA-256 of the official SPHERIC archive before reading it. Output lands in `runs/reproduction/report/`. Pass `--archive PATH` to use a local copy.

## How it works

- **Solver.** Weakly compressible SPH on a uniform lattice, FP32, cubic-spline kernel with support radius `2 × spacing`. Neighbour bins rebuild every substep; the acoustic timestep is rounded down onto the output grid. Outer tank walls use slip projection; the fixed obstacle is represented by solid particles.
- **Features.** At each query location, sample cubic-kernel occupancy on a vertical line and extract five statistics: the 0.5 isosurface height, heights at the 0.30 and 0.70 thresholds, the column integral, and the highest local particle centre.
- **Correction.** A standardized ridge regression predicts fine-minus-coarse height from those five features. Weights are shared across all query locations; dry neighbourhoods return zero.
- **Coupling.** Output-only. The correction reads the current coarse frame and never feeds back into the integrator — the next step continues from unmodified particle state. This keeps the solver bit-identical whether the model is enabled or not.
- **Training.** 0.44 m and 0.66 m reservoirs, two independently integrated spacings each, 35 query locations per frame. Target is the fine-spacing kernel height.

The checkpoint is 742 bytes of JSON — five weights, five means, five scales, one bias. Inspect it directly: [`models/test02.json`](models/test02.json).

## Limitations

- **Interpolation, not extrapolation.** Training depths are 0.44 m and 0.66 m; the reported case is 0.55 m. No evidence yet for geometries, depths, or resolutions outside this range.
- **Amplitude only, not phase.** The correction fixes height error but not timing. In the first run, the corrected curve shows a local peak at 0.525 s where the experiment peaks at 1.325 s. Early oscillations from the coarse solve survive.
- **H4 gain is within noise.** 2.41 → 2.31 cm. Pooled improvement is driven almost entirely by H2 (8.21 → 5.84 cm). Report gauges separately before quoting a pooled number.
- **One benchmark, one tank.** SPHERIC Test 02 only. Gate motion, air phase, surface tension, and experimental wall layers are all omitted from the tank model.
- **Linear model.** Five-feature ridge regression, not a neural surrogate. It is cheap and inspectable; it is also bounded by what those five statistics can express.
- **Timing varies.** First-compile cost, driver version, and particle insertion order all shift wall time and trajectories. Treat the table as one machine's medians, not a spec.

## Citation

If you use this benchmark setup, cite the original experiment:

```bibtex
@techreport{kleefsman2005spheric,
  title  = {A Volume-of-Fluid Based Simulation Method for Wave Impact Problems},
  author = {Kleefsman, K. M. T. and Fekken, G. and Veldman, A. E. P. and Iwanowski, B. and Buchner, B.},
  year   = {2005},
  note   = {SPHERIC Test 02, MARIN}
}
```

## Acknowledgments

The WCSPH kernels derive from Mingrui Zhang's MIT-licensed [SPH_Taichi](https://github.com/erizmr/SPH_Taichi/tree/b02e13a7ce4c4abda144d6d3aaf2a7697f0f72e2) at `b02e13a`. The upstream notice ships with the vendored files; pinned version and local changes are documented in [`UPSTREAM.md`](physicalai_engine/vendor/wcsph/UPSTREAM.md). Benchmark description by Issa and Violeau; measurements by SPHERIC and MARIN.

## License

MIT — see [`LICENSE`](LICENSE).
