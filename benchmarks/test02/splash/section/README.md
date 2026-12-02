# Fine-particle cross-section at 0.600 s

![Fine particles, continuous occupancy and the two isocontours in the tank centre plane](section.png)

The sample is frame 24 of the archived 0.55 m CUDA run at 36.67 mm particle spacing. The crop covers x = 0.344–1.144 m around the obstacle. The heatmap linearly interpolates the two voxel layers bracketing y = 0.500 m. Circles show the projection of particles in the 25 mm slab centred on that plane. The reconstruction uses the complete particle frame, so particles just outside the slab also contribute to the field. The dotted horizontal line marks 0.30 m above the floor.

Above that height, the maximum occupancy is 0.183 on the centre section and 0.337 across the full impact-region width. The right panel plots maxima at each height; their locations can change between layers. Connectivity is measured separately in three dimensions on the whole grid, with the published six-neighbour convention, before restricting measurements to the impact region.

| Occupancy threshold | Wet voxel centres above 0.30 m | Of these, attached to largest wet component | Highest attached centre in impact region |
|---|---:|---:|---:|
| 0.50 | 0 | 0 | 0.1625 m |
| 0.30 | 2 | 0 | 0.1875 m |
| 0.20 | 63 | 4 | 0.3125 m |

The continuous target retains a weak signal aloft. At 0.30 the two elevated voxels are detached; at 0.20 a small connection appears. The physical interpretation of that connection requires comparison with the visible tongue and separated droplets in time-aligned experimental footage. This frame is a development diagnostic. Selecting parameters on this case makes an additional held-out condition necessary for estimating generalization. [Threshold sweep](connectivity.csv) · [Experimental source](https://www.spheric-sph.org/tests/test-02)

## Reproduce the exact frame

The [single-frame particle archive](fine-frame-024.npz) contains the original FP32 coordinates, per-particle volume, time, spacing, backend, original frame index and SHA-256 of the source trajectory. It can be read with the ordinary trajectory reader. From the repository root:

```sh
python -m pip install ".[benchmark,replay]"
python benchmarks/occupancy_section.py --out runs/fine-section
```

Use `--input path/to/trajectory.npz --time 0.60 --y 0.50` to inspect a different frame or plane. The published smoothing width and frozen model are untouched by this diagnostic; the script reads the fine trajectory and computes the pre-threshold occupancy directly.
