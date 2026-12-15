[简体中文](README.zh-CN.md)　·　[MIT](LICENSE)　·　[Python 3.9–3.12](pyproject.toml)　·　CPU / CUDA

# PhysicalAI-Engine

**Where does machine learning improve a fluid simulation?** PhysicalAI-Engine runs a 3D dam break with Taichi on CPU or CUDA. Two models reconstruct water levels and the free surface without changing the particle motion.

**SPHERIC Test 02 · held-out depth of 0.55 m**

- **Water levels.** Against lab measurements, pooled H2/H4 RMSE fell **27%** (6.05 → 4.42 cm). Wall time rose from 5.27 to 5.50 s (**+0.23 s**). [Medians of three runs on one RTX 4080 SUPER](#water-levels-against-the-lab).
- **Splash.** The 3D model improved whole-tank overlap with fine SPH. Near the block during impact, overlap fell in the CUDA run and rose in the CPU run. [Results and sources](benchmarks/test02/summary.json)

**[Watch the replay](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4)**　·　**[Check the numbers on CPU](#check-the-numbers-on-cpu)**　·　**[Run the experiment](#run-the-experiment)**

<a href="https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="benchmarks/test02/splash/impact.png">
    <img src="docs/impact.gif" width="100%" alt="Three synchronized views of water hitting the orange block. Left and center share 3,960 particles. The center uses a learned surface correction. Right is a finer 13,365-particle simulation.">
  </picture>
</a>

*SPHERIC Test 02 · 0.55 m initial depth · 2 s of flow in 81 frames.* Watch the orange block at **0.50–0.80 s** on the simulation clock. The left and middle panels use the same particles. Only the surface reconstruction changes.

| Run | Region and time | Coarse SPH | With 3D correction |
|---|---|---:|---:|
| CUDA | Whole tank · 0–2 s | 0.8473 | **0.8632** |
| CUDA | Near the block · 0.50–0.80 s | **0.1260** | 0.1229 |
| CPU | Whole tank · 0–2 s | 0.8445 | **0.8607** |
| CPU | Near the block · 0.50–0.80 s | 0.1635 | **0.1768** |

**Both runs improved across the tank. At impact, the runs disagree.** Scores measure how well the water-filled cells overlap those of a finer simulation (intersection over union, higher is better). The [water-level comparison](#water-levels-against-the-lab) uses laboratory measurements.

[CUDA counts](benchmarks/test02/splash/frames.csv) · [CPU counts](benchmarks/test02/splash/frames-cpu.csv) · [Still image](benchmarks/test02/splash/impact.png) · [Raw particles](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/raw-particles.mp4) · [Replay methods and CPU results](benchmarks/test02/splash/README.md)

## Who is this for?

| If you work on… | Try this |
|---|---|
| Fluid simulation | [Compare error and wall time](#water-levels-against-the-lab) for a learned correction and two finer particle spacings. |
| Scientific machine learning | [Inspect the gauge weights](models/test02.json) and [3D model](models/test02-volume.json). Test how the choice of output affects local error. |
| Teaching numerical methods | [Recompute the scores on CPU](#check-the-numbers-on-cpu) and explain why a better global score can hide a worse local result. |
| AI agents | [Audit a parameter choice](#checking-an-ai-solver-choice) against archived trajectories, including a forecast that got the direction wrong. |

## Check the numbers on CPU

**From the published CSVs.** Python's standard library is enough. Start with a fresh checkout.

```bash
git clone https://github.com/7insidefragr/PhysicalAI-Engine.git
cd PhysicalAI-Engine
python benchmarks/test02/check_scores.py
```

The [script](benchmarks/test02/check_scores.py) checks that [metrics.json](benchmarks/test02/metrics.json) matches run 1 for all four methods, then computes per-column medians from [repeats.csv](benchmarks/test02/repeats.csv). For 3D overlap it sums intersections and unions before dividing. Look for `0.1260` and `0.1229` on the 13-frame CUDA impact row.

Run `python benchmarks/test02/check_scores.py --json` to reproduce [summary.json](benchmarks/test02/summary.json) from the archived numbers. Neither command runs the solver.

**From archived particles.** For a separate test of an AI-selected solver setting, [download the results ZIP](https://github.com/7insidefragr/PhysicalAI-Engine/releases/download/experiment-staggered-052-r1/staggered-052-results.zip) (69.4 MB). Verify the [SHA-256](benchmarks/ai-iteration/staggered-052/README.md), extract it, and run these commands from the folder containing `ai-iteration-staggered-052`.

```bash
cd ai-iteration-staggered-052
python -m pip install numpy scipy
python audit.py run-001
```

Expect `"decision": "adopt"`, `"fresh_restarts": 6` and `"all_pairwise_metrics_and_frame_counts_reproduced": true`. This recomputes scores from eight archived trajectories. The decision applies to the 0.52 m staggered-baffle case only. [Audit receipt](benchmarks/ai-iteration/staggered-052/audit-mac.json) · [What the AI got wrong](#checking-an-ai-solver-choice)

## Run the experiment

Back in the repository root, use Python 3.9–3.12 in a fresh environment. A CPU is enough to simulate the tank and read both gauges.

```bash
python -m pip install ".[benchmark]"
python -m physicalai_engine.run --backend cpu --model models/test02.json --out runs/prediction.npz
```

```python
import numpy as np

with np.load("runs/prediction.npz") as run:
    print(run["time"][-1])          # 2.0 seconds
    print(run["water_level"][-1])   # H2 and H4 in metres
```

Use `--backend cuda` on an NVIDIA GPU. Omit `--model` for the plain solver. [Run flags](#solver-options) · [Set a new depth](benchmarks/test02/calibration/README.md) · [Record and render trajectories](benchmarks/test02/splash/README.md)

To refit and evaluate the gauge model, run the **full gauge benchmark** on CUDA.

```bash
python benchmarks/reproduce.py --backend cuda
```

This fits the model at 0.44 m and 0.66 m, repeats the held-out 0.55 m case three times, and checks the SHA-256 of the official SPHERIC archive before reading the workbook. Use `--archive PATH` for a local copy. Results go to `runs/reproduction/report/`. For the separate 3D benchmark, install `".[replay]"` and follow the [splash protocol](benchmarks/test02/splash/README.md).

## Water levels against the lab

The [SPHERIC Test 02](https://www.spheric-sph.org/tests/test-02) comparison uses 81 samples per gauge, every 25 ms from 0 to 2 s. Each sample at H2 (downstream of the gate) and H4 (reservoir) has equal weight in the pooled RMSE. Most of the improvement comes from H2.

Error and timing columns report medians of three runs per method on one RTX 4080 SUPER. The two reconstructions use identical coarse frames for scoring. We time separate complete runs with and without the correction.

| Method | Particles | Wall time | H2 RMSE | H4 RMSE | Pooled RMSE |
|---|---:|---:|---:|---:|---:|
| Coarse SPH, 55 mm | 3,960 | 5.27 s | 8.21 cm | 2.41 cm | 6.05 cm |
| Coarse SPH + correction | 3,960 | 5.50 s | 5.84 cm | 2.31 cm | 4.42 cm |
| Cost control, 53 mm | 4,370 | 6.25 s | 7.55 cm | 2.47 cm | 5.71 cm |
| Fine SPH, 36.67 mm | 13,365 | 8.45 s | 5.01 cm | 1.85 cm | 3.78 cm |

The correction ran **0.75 s** faster than the 53 mm control with **1.29 cm** lower pooled RMSE. Fine SPH reduced the error by a further **0.64 cm** at **+2.95 s** relative to the corrected run.

### Which numbers should I use?

| Source | What it contains | Pooled RMSE, coarse → corrected |
|---|---|---|
| [summary.json](benchmarks/test02/summary.json) | Headline medians and separate 3D scores | **6.05 → 4.42 cm** |
| [repeats.csv](benchmarks/test02/repeats.csv) | Three runs per method, errors in cm | Runs 1–3, before aggregation |
| [metrics.json](benchmarks/test02/metrics.json) | Run 1 only, errors in metres | **4.63 → 3.78 cm** after conversion |

The **27%** reduction compares the two unrounded median errors. The **+0.23 s** is the difference between median wall times. Timing includes initialization, simulation and output to memory. [Timing protocol](benchmarks/test02/METHOD.md) · [Simulated traces from run 1](benchmarks/test02/simulated.csv)

![Run-by-run comparison and column medians. The gauge correction lowered pooled error and increased wall time in all three runs.](docs/test02-runs.svg)

The water-level traces below show **run 1**.

![H2 downstream and H4 in the reservoir, comparing the laboratory traces to coarse, corrected and fine simulations](benchmarks/test02/water-level.png)

<details>
<summary>Error versus wall time for all three runs</summary>

![Gauge errors and wall times for each method and repeat](benchmarks/test02/error-time.png)

</details>

## Checking an AI solver choice

In a separate experiment, Cosmos-Reason2-8B proposed reducing fluid particle spacing from 36.67 to 30 mm. The proposal was sealed before validation. On a 0.52 m tank with staggered baffles, all four comparisons against two numerical references improved impact IoU by 0.082–0.125. Both candidate runs met the 8 s solver budget.

**The model got the direction of change wrong.** It predicted less water in the region. The two validation runs measured increases of 1.884 L and 1.990 L. In a second, 0.54 m case with a central gap, the scored AI trial chose the same spacing as a fixed 30 mm policy.

[Sealed proposal](benchmarks/ai-iteration/staggered-052/run-001/proposal.json) · [Decision](benchmarks/ai-iteration/staggered-052/run-001/decision.json) · [Experiment log](benchmarks/ai-iteration/staggered-052/RUN.md) · [Fixed-policy comparison](benchmarks/ai-iteration/policy-trial/)

## How it works

- **Simulation.** The weakly compressible smoothed particle hydrodynamics (WCSPH) solver moves particles on CPU or CUDA. It rebuilds neighbour bins every substep and samples a cubic-spline kernel with support radius twice the particle spacing.
- **Gauge heights.** A [five-feature ridge model](models/test02.json) learns the height difference between coarse and fine solutions at 35 training probes per frame. It uses three occupancy thresholds, the column integral and the highest nearby particle centre. Dry neighbourhoods return zero.
- **3D surface.** A [separate model](models/test02-volume.json) corrects local liquid occupancy. Both models read the current coarse frame. Neither changes the particle trajectory.

### Solver options

| Flag | Default | Notes |
|---|---|---|
| `--backend` | `cpu` | `cpu` or `cuda` |
| `--spacing` | `0.055` | Particle spacing, m. Range 0.01–0.10 |
| `--height` | `0.55` | Reservoir fill height, m. Range 0.1–0.9 |
| `--duration` | `2.0` | Physical time, s |
| `--interval` | `0.025` | Output interval, s |
| `--model` | off | JSON checkpoint. Omit for plain kernel reconstruction |
| `--training` | off | Sample all 35 training probes instead of the 2 gauges |

The gauge checkpoint requires the spacing used in training. The runner rejects a mismatch.

## Limitations

- **Transfer.** The Test 02 correction has evidence for interpolation at one held-out depth in one geometry. The baffle trials test solver settings separately. New shapes, depths and resolutions need their own validation.
- **Timing and local error.** In the first replicate, the corrected H2 trace first peaked at 0.525 s and the experiment at 1.325 s. The small H4 improvement is within run-to-run variation.
- **Splash detail.** The grid covers the lower 1.20 m of the tank. Spray can travel higher, and the 3D correction does not enforce volume conservation. Two trajectory pairs cannot establish a general improvement in splash recovery.
- **Calibration.** Four experimental frames left droplet separation unresolved. The [offline decision](benchmarks/test02/calibration/results/offline/decision.json) retained the 0.50 surface threshold. [Cases and evidence](benchmarks/test02/calibration/README.md)
- **Physical scope.** The tank omits gate motion, air, surface tension and experimental wall layers. Compilation, drivers, and neighbour insertion order can change timings or trajectories.

## Contribute a reproduction

Did your machine give a different result? [Report a reproduction](https://github.com/7insidefragr/PhysicalAI-Engine/issues/new?template=reproduction.yml) with the command, revision, hardware and observed values. Both agreements and discrepancies help. [Contributor guide and review example](CONTRIBUTING.md)

## Citation

Please cite the original experiment when using this benchmark.

```bibtex
@techreport{kleefsman2005spheric,
  title  = {A Volume-of-Fluid Based Simulation Method for Wave Impact Problems},
  author = {Kleefsman, K. M. T. and Fekken, G. and Veldman, A. E. P. and Iwanowski, B. and Buchner, B.},
  year   = {2005},
  note   = {SPHERIC Test 02, MARIN}
}
```

## Acknowledgments

The WCSPH kernels derive from Mingrui Zhang's MIT-licensed [SPH_Taichi](https://github.com/erizmr/SPH_Taichi/tree/b02e13a7ce4c4abda144d6d3aaf2a7697f0f72e2) at `b02e13a`. The upstream notice ships with the vendored files. The pinned version and local changes are documented in [`UPSTREAM.md`](physicalai_engine/vendor/wcsph/UPSTREAM.md). Issa and Violeau describe the benchmark. SPHERIC and MARIN provide the measurements.

## License

[MIT](LICENSE)
