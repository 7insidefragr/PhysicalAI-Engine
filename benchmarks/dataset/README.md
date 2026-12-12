# dambreak-v1: DFSPH dam breaks against a box

`generate.py` samples 7 scene parameters (water depth and column length; obstacle x, y,
length, width, height), runs DFSPH (`physicalai_engine/fast_sph.py`) at 1 cm spacing for
2 s and stores a 10 ms water-depth map (64 x 20), the 1 ms pressure force on the obstacle
and 50 ms snapshots of 10 000 tracked particles. See the module docstring for the format.

First generation (2 x RTX 4080 SUPER, about 64 min wall clock, 614 MB):

| split | cases | particles | mean time / case | peak force (10 ms avg) |
|---|---|---|---|---|
| train  | 100 | 0.26-1.00 M | 57 s | 45-1047 N |
| interp | 16  | 0.30-1.07 M | 58 s | 45-763 N |
| extrap | 16  | 0.46-1.09 M | 70 s | 69-1462 N |

All 132 runs completed; liquid volume drifts at most 0.04 % over 2 s.

## Parametric baseline (`summarize.py`)

Kernel ridge regression from the 7 parameters to PCA coefficients of the whole output,
trained on the 100 train cases:

| | depth movie rel. L2 | force history rel. L2 | peak force rel. error |
|---|---|---|---|
| interp, kernel ridge | 0.17 | 0.44 | 28 % |
| interp, nearest training case | 0.31 | 0.59 | 41 % |
| extrap, kernel ridge | 0.25 | 0.54 | 44 % |
| extrap, nearest training case | 0.30 | 0.60 | 41 % |

The depth field is learnable from parameters alone; the impact force is not. Its timing
and peak depend on the wave front hitting the box, which a global regression blurs.
A learned simulator (GNN on particles or an FNO on the depth field) has to beat these numbers.

## Autoregressive FNO (`train_fno.py`)

Two previous depth maps + obstacle height map -> depth map 20 ms later (residual, 6.6 M
parameters, 6-step push-forward curriculum, 80 epochs, 16.5 min on one RTX 4080 SUPER).
Each test case is rolled out for 2 s from its initial depth map alone.

| | train (16 cases) | interp | extrap |
|---|---|---|---|
| FNO rollout rel. L2 | 4.6 % | 11.8 % | 13.9 % |
| kernel ridge baseline | - | 17.2 % | 24.9 % |

A 2 s rollout takes 0.11 s on the GPU, against ~57 s for DFSPH (~500x). The gap between
train and test (4.6 % vs 11.8 %) says the model is data-limited at 100 cases.

## 3-D models (dambreak-v2)

dambreak-v2 is the same 132 cases rerun with `generate.py`, which now also stores the 3-D
volume fraction and velocity on a 64 x 20 x 24 grid of ~5 cm cells every 20 ms (1.6 GB in all).
Every model is given the first 6 frames (0-0.1 s) and rolls out the remaining 95 steps to 2 s.
Errors are relative L2 over those 95 frames against DFSPH; "depth" is the water depth obtained by
summing the predicted volume fraction over z, scored against the particle-counted depth map.

| model | parameters | train | interp depth | extrap depth | interp fraction | extrap fraction | 2 s rollout |
|---|---|---|---|---|---|---|---|
| FNO 2D (depth only, from t = 0) | 6.6M | 16.5 min | 12.4% | 14.6% | - | - | 0.11 s |
| FNO 3D (`train_fno3d.py`) | 16.8M | 54 min | **8.6%** | **12.1%** | 11.9% | 18.1% | 0.14 s |
| Walrus zero-shot (4 cases per split) | 1.29B | - | 95% | 100% | 95% | 98% | ~165 s |
| Walrus fine-tuned, lr 3e-5 (`finetune_walrus.py`) | 1.29B | 2.4 h | 72% | - | 73% | - | ~165 s |
| Walrus fine-tuned, lr 1e-4 | 1.29B | 2.4 h | - | 66% | - | 69% | ~165 s |

The 3-D FNO is the best model and also beats the 2-D FNO on water depth. Walrus does not
work here yet. Zero-shot, it predicts almost no change and the water column stays where it is.
After 700 optimizer steps (1400 one-step samples, about 15 per case) of full fine-tuning, the
column starts to spread but still lags far behind DFSPH. The first fine-tune used the
pretraining MAE loss and had the same frozen behaviour; with MSE the training loss falls from
1.0 to about 0.35 and is still falling, so this is undertrained rather than converged. One
training sample takes 6 s on a 4080 SUPER (25 GB with every block checkpointed and a 4-frame
history), against milliseconds for the FNO.

Notes on the Walrus setup: its 3-D patching needs every axis to be a multiple of 64, so the
volume is copied up to 64^3 and averaged back (exactly invertible); the volume fraction uses the
pretrained `concentration` embedding, the liquid flux `momentum_x/y/z` and the obstacle `mask`.
The time attention exceeds the CUDA grid limit of the fused attention kernels at 64^3 and is run
in chunks.
