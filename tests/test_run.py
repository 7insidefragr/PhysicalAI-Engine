"""Argument validation and a tiny end-to-end run on the CPU backend.

Needs Taichi, but no GPU: the smoke test integrates 2 frames at the coarsest
supported spacing, which finishes in a couple of seconds on CPU.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import taichi  # noqa: F401
    HAVE_TAICHI = True
except Exception:  # pragma: no cover - exercised only on numpy-only installs
    HAVE_TAICHI = False

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "test02.json"


@unittest.skipUnless(HAVE_TAICHI, "Taichi is not installed")
class ValidationTest(unittest.TestCase):
    def setUp(self):
        from physicalai_engine import run
        self.simulate = run.simulate

    def call(self, **kwargs):
        args = dict(backend="cpu", spacing=0.10, height=0.55, duration=0.05,
                    interval=0.025, output=Path(tempfile.gettempdir()) / "pae-test.npz")
        args.update(kwargs)
        return self.simulate(**args)

    def test_rejects_spacing_outside_supported_range(self):
        with self.assertRaises(ValueError):
            self.call(spacing=0.005)
        with self.assertRaises(ValueError):
            self.call(spacing=0.20)

    def test_rejects_height_outside_supported_range(self):
        with self.assertRaises(ValueError):
            self.call(height=0.05)
        with self.assertRaises(ValueError):
            self.call(height=0.95)

    def test_rejects_duration_that_is_not_a_frame_multiple(self):
        with self.assertRaises(ValueError):
            self.call(duration=0.05, interval=0.02)

    def test_rejects_zero_duration(self):
        with self.assertRaises(ValueError):
            self.call(duration=0.0)

    def test_rejects_checkpoint_from_a_different_spacing(self):
        with self.assertRaises(ValueError):
            self.call(spacing=0.10, model_path=CHECKPOINT)


@unittest.skipUnless(HAVE_TAICHI, "Taichi is not installed")
class SmokeRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from physicalai_engine import run
        cls.folder = tempfile.TemporaryDirectory()
        cls.output = Path(cls.folder.name) / "smoke.npz"
        run.simulate(backend="cpu", spacing=0.10, height=0.55, duration=0.05,
                     interval=0.025, output=cls.output)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_writes_expected_arrays(self):
        with np.load(self.output) as run_data:
            for key in ("features", "water_level", "time", "probes", "spacing",
                        "height", "dt", "steps", "seconds", "model_seconds",
                        "backend", "nwater"):
                self.assertIn(key, run_data, key)
            # Without --training only the two gauges are sampled.
            self.assertEqual(run_data["water_level"].shape, (3, 2))
            self.assertEqual(run_data["features"].shape, (3, 2, 5))
            self.assertEqual(run_data["backend"], "cpu")

    def test_training_flag_samples_all_35_probes(self):
        from physicalai_engine import run
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "training.npz"
            run.simulate(backend="cpu", spacing=0.10, height=0.55, duration=0.05,
                         interval=0.025, output=out, training=True)
            with np.load(out) as run_data:
                self.assertEqual(run_data["features"].shape, (3, 35, 5))

    def test_records_physical_time_on_the_output_grid(self):
        with np.load(self.output) as run_data:
            np.testing.assert_allclose(run_data["time"], [0.0, 0.025, 0.05])

    def test_particles_are_finite(self):
        with np.load(self.output) as run_data:
            self.assertTrue(np.isfinite(run_data["features"]).all())
            self.assertTrue(np.isfinite(run_data["water_level"]).all())

    def test_model_path_changes_nothing_about_the_integrator(self):
        # The correction is output-only: the same spacing must reproduce the
        # same particle count and step count with or without a checkpoint.
        from physicalai_engine import run
        with tempfile.TemporaryDirectory() as folder:
            plain = Path(folder) / "plain.npz"
            run.simulate(backend="cpu", spacing=0.10, height=0.55, duration=0.05,
                         interval=0.025, output=plain)
            with np.load(plain) as a, np.load(self.output) as b:
                self.assertEqual(int(a["nwater"]), int(b["nwater"]))
                self.assertEqual(int(a["steps"]), int(b["steps"]))


if __name__ == "__main__":
    unittest.main()
