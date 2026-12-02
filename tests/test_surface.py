"""Tests for the free-surface sampler and the output-only ridge correction.

These run on numpy alone: no GPU, no Taichi initialisation.
"""
import unittest

import numpy as np

from physicalai_engine.surface import FEATURES, PROBES, fit, predict, sample_surface


def slab(height, spacing, x_range=(0.2, 3.1), y_range=(0.1, 0.9)):
    """Regular lattice filling a flat slab, standing in for a settled reservoir."""
    xs = np.arange(x_range[0], x_range[1], spacing)
    ys = np.arange(y_range[0], y_range[1], spacing)
    zs = np.arange(spacing, height + spacing / 2, spacing)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


def trajectory(spacing, height, seed, frames=40):
    """Synthetic coarse/fine pair with the array layout produced by run.py."""
    rng = np.random.default_rng(seed)
    n = len(PROBES)
    base = rng.uniform(0.05, 0.40, size=(frames, n))
    features = np.empty((frames, n, len(FEATURES)))
    features[..., 0] = base
    features[..., 1] = base * 0.90
    features[..., 2] = base * 1.10
    features[..., 3] = base * 0.80
    features[..., 4] = base * 1.50
    return dict(features=features, time=np.arange(frames) * 0.025,
                probes=PROBES.copy(), spacing=spacing, height=height)


class ProbeLayoutTest(unittest.TestCase):
    def test_probe_count(self):
        # H2, H4 plus 11 x 3 spatial training locations
        self.assertEqual(PROBES.shape, (35, 2))

    def test_gauges_come_first(self):
        np.testing.assert_allclose(PROBES[0], (0.992, 0.5))
        np.testing.assert_allclose(PROBES[1], (2.638, 0.5))

    def test_feature_schema_is_five_entries(self):
        self.assertEqual(len(FEATURES), 5)
        self.assertEqual(FEATURES[0], "kernel_height")


class SampleSurfaceTest(unittest.TestCase):
    def test_rejects_nonfinite_particles(self):
        points = slab(0.5, 0.055)
        points[0, 2] = np.nan
        with self.assertRaises(FloatingPointError):
            sample_surface(points, 0.055, 0.055 ** 3)

    def test_dry_probe_returns_zeros(self):
        # Reservoir only on the right; the downstream gauge must stay dry.
        points = slab(0.5, 0.055, x_range=(2.0, 3.1))
        features = sample_surface(points, 0.055, 0.055 ** 3)
        dry = features[PROBES[:, 0] < 1.5]
        np.testing.assert_array_equal(dry, np.zeros_like(dry))

    def test_output_shape_matches_probe_count(self):
        points = slab(0.5, 0.055)
        features = sample_surface(points, 0.055, 0.055 ** 3)
        self.assertEqual(features.shape, (len(PROBES), len(FEATURES)))

    def test_height_sits_half_a_spacing_above_the_top_layer(self):
        # The 0.5 isosurface of a flat lattice lands half a cell above the
        # uppermost particle centre; this calibrates the sampler's bias.
        spacing = 0.055
        points = slab(0.55, spacing)
        features = sample_surface(points, spacing, spacing ** 3)
        wet = features[:, -1] > 0
        self.assertTrue(wet.any())
        np.testing.assert_allclose(features[wet, 0], points[:, 2].max() + spacing / 2, atol=0.01)

    def test_height_is_monotone_in_fill_depth(self):
        shallow = sample_surface(slab(0.30, 0.055), 0.055, 0.055 ** 3)
        deep = sample_surface(slab(0.60, 0.055), 0.055, 0.055 ** 3)
        self.assertGreater(deep[:, 0].mean(), shallow[:, 0].mean() + 0.1)

    def test_occupancy_scales_with_particle_volume(self):
        points = slab(0.55, 0.055)
        thin = sample_surface(points, 0.055, 0.055 ** 3)
        thick = sample_surface(points, 0.055, 2 * 0.055 ** 3)
        self.assertGreater(thick[:, 3].mean(), thin[:, 3].mean())


class FitTest(unittest.TestCase):
    def test_rejects_misaligned_trajectories(self):
        coarse = trajectory(0.055, 0.44, 0)
        fine = trajectory(0.03667, 0.44, 1)
        fine["time"] = fine["time"] + 1.0
        with self.assertRaises(ValueError):
            fit([(coarse, fine)])

    def test_rejects_coarse_not_coarser(self):
        coarse = trajectory(0.055, 0.44, 0)
        fine = trajectory(0.055, 0.44, 1)
        with self.assertRaises(ValueError):
            fit([(coarse, fine)])

    def test_rejects_height_mismatch(self):
        coarse = trajectory(0.055, 0.44, 0)
        fine = trajectory(0.03667, 0.45, 1)
        with self.assertRaises(ValueError):
            fit([(coarse, fine)])

    def test_recovers_a_constant_residual(self):
        coarse = trajectory(0.055, 0.44, 0)
        fine = trajectory(0.03667, 0.44, 1)
        fine["features"] = fine["features"].copy()
        fine["features"][..., 0] = coarse["features"][..., 0] + 0.01
        model = fit([(coarse, fine)])
        predicted = predict(coarse["features"], model)
        np.testing.assert_allclose(predicted, fine["features"][..., 0], atol=2e-3)

    def test_records_training_metadata(self):
        coarse = trajectory(0.055, 0.44, 0)
        fine = trajectory(0.03667, 0.44, 1)
        model = fit([(coarse, fine)])
        self.assertAlmostEqual(model["spacing"], 0.055)
        self.assertEqual(model["training_heights"], [0.44])
        self.assertEqual(model["features"], FEATURES)
        self.assertEqual(len(model["weights"]), len(FEATURES))
        self.assertEqual(model["ridge"], 0.01)


class PredictTest(unittest.TestCase):
    def setUp(self):
        coarse = trajectory(0.055, 0.44, 0)
        fine = trajectory(0.03667, 0.44, 1)
        fine["features"][..., 0] = coarse["features"][..., 0] + 0.01
        self.model = fit([(coarse, fine)])

    def test_dry_frames_stay_zero(self):
        dry = np.zeros((3, len(PROBES), len(FEATURES)))
        np.testing.assert_array_equal(predict(dry, self.model), np.zeros((3, len(PROBES))))

    def test_never_predicts_negative_height(self):
        features = np.zeros((1, len(PROBES), len(FEATURES)))
        features[..., 0] = 1e-4
        features[..., -1] = 1e-4
        self.assertTrue(np.all(predict(features, self.model) >= 0))

    def test_rejects_foreign_feature_schema(self):
        broken = dict(self.model)
        broken["features"] = list(reversed(FEATURES))
        with self.assertRaises(ValueError):
            predict(np.zeros((1, len(PROBES), len(FEATURES))), broken)


if __name__ == "__main__":
    unittest.main()
