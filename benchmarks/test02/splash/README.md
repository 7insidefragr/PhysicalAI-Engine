# SPHERIC 02 · three-dimensional splash reconstruction

[Three-way surface replay](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4) · [Fine surface and dilute spray](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/fine-surface.mp4) · [Raw particle comparison](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/raw-particles.mp4)

![One synchronized frame at 0.65 seconds](impact.png)

Follow the orange obstacle from **0.50 to 0.80 s on the simulation clock**. The movie plays 81 samples at 16 frames/s. Each simulation sample is 25 ms apart. Left and centre use the exact same 3,960 coarse particles. The centre applies a fitted three-dimensional residual to the liquid occupancy field. The right panel uses an independent 13,365-particle fine trajectory. Every panel uses the same camera, physical bounds and 0.5 isosurface. A single-surface mode can overlay raw particles from dilute spray; the three-way comparison uses surfaces alone.

## What improved

The table uses one held-out 0.55 m reservoir trajectory pair stepped on CUDA. IoU is the number of wet voxels shared with fine SPH divided by the number wet in either field, summed across the specified frames before division. A larger value means greater agreement with the numerically reconstructed fine surface. [Per-frame intersection and union counts](frames.csv)

| Time interval and region | Coarse | Coarse + 3-D model |
|---|---:|---:|
| 0–2 s, tank evaluation volume | 0.8473 | 0.8632 |
| 0–2 s, above and around the obstacle | 0.3157 | 0.3772 |
| 0.50–0.80 s, tank evaluation volume | 0.9215 | 0.9286 |
| **0.50–0.80 s, above and around the obstacle** | **0.1260** | **0.1229** |

The overall metric rises while the obstacle-region overlap falls slightly during impact. The local correction smooths parts of the free surface. These results provide no evidence of better splash recovery in that interval. The 6.05 to 4.42 cm result in the main README belongs to the separate gauge model.

As an independent replay check, the documented command was also run end to end with the CPU solver (Taichi 1.7.3) and the same frozen checkpoint. Whole-tank IoU over 2 s rose from 0.8445 to 0.8607. The 0.50–0.80 s obstacle-region score rose from 0.1635 to 0.1768. The direction of the impact-window change differed between the two trajectory pairs. [CPU per-frame scores](frames-cpu.csv)

The official MARIN comparison movie displays simulation time in the left panel and laboratory footage on the right. Around its 0.60 s frame, a visible plume rises close to the block. At 0.60 s in this run the highest raw particle in our obstacle region reaches about 0.60 m in coarse SPH and 1.36 m in fine SPH. The connected liquid tip in the same region is only 0.19 m (coarse) or 0.16 m (corrected and fine). We use the movie for a time-matched visual check only. A calibrated camera projection and segmented contours would be needed to report an experimental silhouette error. [SPHERIC Test 02, experiment and original movie](https://www.spheric-sph.org/tests/test-02)

One fine particle can travel much higher than the principal body of water. The highest raw fine particle in this CUDA run reached 4.87 m; two were above 4 m in that frame. All exported coordinates retain their full height. The liquid-field grid covers only the lower 1.20 m. The raw particle movie also includes an all-height inset. The CSV records the maximum and the number of particles above the crop in each frame.

The [0.60 s fine-particle cross-section](section/README.md) shows the continuous training target alongside the 0.30 and 0.50 contours. The original particle frame and three-dimensional connectivity counts are included for independent inspection.

## Run and replay

Install from the checkout with Python 3.9–3.12.

```bash
python -m pip install ".[replay]"
python benchmarks/reproduce_splash.py --backend cuda
```

This produces fresh coarse/fine replays, the three movies, a poster and per-frame scores under a new directory, `runs/splash`. Use `--backend cpu` for CPU stepping, `--work DIR` to choose another output directory, and `--train` to regenerate the four training trajectories and refit the volumetric checkpoint.

To use the normal solver entry point or compare a coarse trajectory before a fine run exists:

```bash
python -m physicalai_engine.run --backend cuda --spacing 0.055 --height 0.55 --out runs/probes.npz --trajectory runs/coarse.npz
python -m physicalai_engine.replay runs/coarse.npz --model models/test02-volume.json --out runs/model-ablation.mp4
python -m physicalai_engine.replay runs/coarse.npz --particles --out runs/particles.mp4
```

To extract raw positions from any frame:

```python
from physicalai_engine.trajectory import Trajectory

with Trajectory("runs/coarse.npz") as run:
    xyz = run.frame(24)       # shape (nwater, 3), FP32, metres
    print(run.time[24], xyz.shape)
```

Recording writes one compressed array at a time to a separate archive. Particle indices are stable in this solver. Metadata records time, spacing, initial depth, fluid-particle count, per-particle volume and backend. Original probe-only outputs can still be read as before; reproducing positions from those runs requires a new simulation.

## Model and evaluation volume

Training uses complete, independently integrated coarse/fine trajectories at 0.44 and 0.66 m initial depth. The 0.55 m run and the laboratory records are excluded from fitting. The model learns the fine-minus-coarse local volumetric occupancy, using eight features from the coarse field and a ridge penalty of 0.0002. The feature channels include three spatial scales, a vertical derivative, a scale difference and quadratic terms. The fit draws up to 4,096 wet-neighbourhood voxels per training frame with seed 1729. The residual has no intercept, leaving fully empty neighbourhoods empty. Its output can contain overhangs or disconnected volumes. The model creates no new SPH particles and does not feed forces back into the integrator. [Checkpoint](../../../models/test02-volume.json)

The grid has 129 × 40 × 48 cell centres at 25 mm pitch. Cloud-in-cell particle volume deposition and a Gaussian kernel with standard deviation 0.58 particle spacings produce the initial occupancy estimate. The obstacle interior is masked for all methods. The evaluation region around the obstacle uses |x − 0.744| < 0.4 m, |y − 0.5| < 0.35 m and z ≥ 0.161 m. Tip heights are the highest qualifying voxel centre belonging to the largest six-connected wet component; a blank CSV value indicates no such centre. Reconstruction is output-only and does not enforce volume conservation.

The published trajectories use Taichi 1.7.4, Python 3.12 and a single RTX 4080 SUPER. Model fitting, volumetric reconstruction and video rendering use NumPy/SciPy on CPU. The original gauge benchmark timings exclude particle export and volumetric reconstruction. No end-to-end speedup is claimed for this stage.
