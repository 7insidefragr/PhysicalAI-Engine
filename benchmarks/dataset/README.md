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
