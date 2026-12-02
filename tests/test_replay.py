"""Regression coverage for streamed archives, replay compatibility and 3-D topology."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from physicalai_engine.trajectory import Trajectory, record

try:
    from physicalai_engine.detail import LEVEL, SHAPE, aligned, load_model, reconstruct
    from physicalai_engine.replay import compare, mesh_primitives
    HAVE_REPLAY = True
except ImportError:
    HAVE_REPLAY = False

ROOT = Path(__file__).resolve().parents[1]


class ArchiveTests(unittest.TestCase):
    def test_round_trip_and_interrupted_replacement(self):
        xyz = np.array([[1.2, .5, .33], [.2, .5, 2.4]], dtype="f4")
        tank = SimpleNamespace(volume=.00016, nwater=2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frames.npz"
            with record(path, [0, .025], tank, .055, .55, "cpu") as emit:
                emit(0, xyz)
                emit(1, xyz + .01)
            with self.assertRaises(RuntimeError):
                with record(path, [0], tank, .055, .55, "cpu") as emit:
                    emit(0, xyz)
                    raise RuntimeError("aborted run")
            with Trajectory(path) as trajectory:
                np.testing.assert_array_equal(trajectory.frame(1), xyz + .01)
                self.assertEqual(trajectory.volume, tank.volume)
            self.assertEqual(list(Path(temp).iterdir()), [path])

    def test_missing_frames_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "broken.npz"
            np.savez(path, format_version=1, time=[0, .025], spacing=.055, height=.55,
                     volume=.001, nwater=1)
            with self.assertRaises(ValueError):
                Trajectory(path)


@unittest.skipUnless(HAVE_REPLAY, "install the replay extra")
class VolumeTests(unittest.TestCase):
    def test_checkpoint_supports_a_disconnected_overhead_surface(self):
        model = load_model(ROOT / "models/test02-volume.json", .055)
        base = np.zeros(SHAPE, np.float32)
        base[80:95, 15:27, :7] = 1
        base[84:90, 18:24, 20:26] = 1
        before = base.copy()
        prediction = reconstruct(base, model)
        np.testing.assert_array_equal(base, before)
        self.assertGreater(prediction[87,21,23], LEVEL)
        self.assertLess(prediction[87,21,14], LEVEL)
        self.assertGreater(len(mesh_primitives(prediction)), 0)
        row = compare(0, 0, "self", prediction, prediction)
        self.assertEqual(row["tank_union"], row["tank_intersection"])

    def test_incompatible_inputs(self):
        with self.assertRaises(ValueError):
            load_model(ROOT / "models/test02-volume.json", .04)
        coarse = SimpleNamespace(time=np.array([0.,.1]), height=.55, spacing=.055)
        different_time = SimpleNamespace(time=np.array([0.,.2]), height=.55, spacing=.03667)
        with self.assertRaises(ValueError):
            aligned(coarse, different_time)
