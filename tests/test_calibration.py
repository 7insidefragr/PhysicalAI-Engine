"""Regression tests for visible topology, decision gates and config-only execution."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from physicalai_engine import calibration as cal
    from physicalai_engine.splash_evidence import Camera, score_image

    HAVE_REPLAY = True
except ImportError:
    HAVE_REPLAY = False

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "benchmarks/test02/calibration"


@unittest.skipUnless(HAVE_REPLAY, "install the replay extra")
class ImageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((5, 11), bool)
        self.mask[2, 1:5] = True
        self.mask[2, 8] = True
        self.unknown = np.zeros_like(self.mask)
        self.labels = {}
        for key, x in (("base", 1), ("tongue", 4), ("gap", 6), ("droplet", 8)):
            self.labels[key] = np.zeros_like(self.mask)
            self.labels[key][2, x] = True

    def score(self):
        return score_image(self.mask, self.labels, self.unknown)

    def test_detect_both_false_connection_and_lost_tongue(self):
        self.assertEqual(self.score()["tongue_recall"], 1)
        self.assertEqual(self.score()["bridge"], 0)
        self.mask[2, 5:8] = True
        self.assertEqual(self.score()["bridge"], 1)
        self.assertEqual(self.score()["gap_fill"], 1)
        self.mask[2, 3] = False
        self.assertEqual(self.score()["tongue_recall"], 0)
        self.assertEqual(self.score()["visible_tongue_support"], 1)

    def test_missing_observation_occluded_path_and_disappearing_drop(self):
        self.unknown[2, 5:8] = True
        self.assertIsNone(self.score()["bridge"])
        self.unknown[:] = False
        self.mask[2, 8] = False
        self.assertEqual(self.score()["droplet_recall"], 0)
        self.labels["gap"][:] = False
        self.assertIsNone(self.score()["bridge"])

    def test_verified_camera_needs_independent_checkpoints(self):
        evidence = cal.read(EXAMPLE / "evidence/marin.json")
        evidence["registration"] = "verified"
        with self.assertRaisesRegex(ValueError, "checkpoints"):
            Camera(evidence, np.array([0.6]))


@unittest.skipUnless(HAVE_REPLAY, "install the replay extra")
class DecisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.state = self.folder / "policy"
        self.suite = self.folder / "suite.json"
        self.baseline = cal.policy_at(self.state)
        suite = cal.read(EXAMPLE / "suite.json")
        suite["levels"] = [0.2, 0.3, 0.5]
        self.calls = []
        self.bridge = False
        self.negative_labels = True
        self.holdout_fails = False
        for role, height in (("development", 0.55), ("regression", 0.52), ("holdout", 0.6)):
            case = cal.read(EXAMPLE / "cases/dev.json")
            case.update(id=role, height=height, model=str(ROOT / "models/test02-volume.json"))
            cal.write(self.folder / (role + ".json"), case)
            suite[role] = [role + ".json"]
        cal.write(self.suite, suite)

    def synthetic_scores(self, path, policy, levels, out, *, search):
        # Supply deterministic pixel/count measurements to exercise the real decision and registry.
        role = path.stem
        self.calls.append((role, list(levels)))
        observed = role == "development"
        case = dict(
            case=role,
            height=cal.read(path)["height"],
            status="evaluated",
            backend="cpu",
            input_sha256={k: role + k for k in ("coarse", "fine")},
            summaries={},
            reference="labels" if observed else None,
            registration="verified" if observed else "absent",
        )
        rows = []
        for level in levels:
            case["summaries"][str(level)] = {}
            for source in ("fine", "corrected"):
                sample = []
                for time in (0.5, 0.55, 0.6):
                    match = 5 if role == "holdout" and self.holdout_fails and level != 0.5 else 90
                    row = dict(
                        time_s=time,
                        source=source,
                        level=level,
                        impact_intersection=match,
                        impact_union=100,
                        tank_intersection=90,
                        tank_union=100,
                    )
                    if observed:
                        row.update(tongue_recall={0.2: 1.0, 0.3: 0.9, 0.5: 0.7}[level])
                        if self.negative_labels:
                            row.update(
                                bridge=float(self.bridge and level != 0.5),
                                gap_fill=0.0,
                                droplet_recall=1.0,
                            )
                    sample.append(row)
                rows.extend(sample)
                case["summaries"][str(level)][source] = cal.summarize(sample)
        return case, rows

    def run_suite(self):
        with patch.object(cal, "evaluate", side_effect=self.synthetic_scores):
            return cal.calibrate(self.suite, self.folder / "results", self.state)

    def test_single_winner_is_committed_with_history(self):
        decision = self.run_suite()
        self.assertEqual(decision["action"], "adopt")
        self.assertEqual(self.calls[-1], ("holdout", [0.5, 0.2]))
        self.assertEqual(decision["holdouts"][0]["validation"], "numerical_transfer_only")
        current = cal.policy_at(self.state)
        self.assertEqual(current["level"], 0.2)
        self.assertEqual(current["parent"], self.baseline["version"])
        with self.assertRaisesRegex(RuntimeError, "changed"):
            cal.promote(self.state, self.baseline, 0.3, {})
        self.assertEqual(cal.policy_at(self.state), current)

    def test_holdout_failure_keeps_old_version_without_retry(self):
        self.holdout_fails = True
        self.assertEqual(self.run_suite()["action"], "retain_after_holdout")
        self.assertEqual([c for c in self.calls if c[0] == "holdout"], [("holdout", [0.5, 0.2])])
        self.assertEqual(cal.policy_at(self.state), self.baseline)

    def test_all_candidates_connect_separated_drop(self):
        self.bridge = True
        self.assertEqual(self.run_suite()["action"], "retain")
        self.assertNotIn("holdout", [c[0] for c in self.calls])

    def test_missing_negative_labels_stop_before_holdout(self):
        self.negative_labels = False
        self.assertEqual(self.run_suite()["action"], "insufficient_evidence")
        self.assertNotIn("holdout", [c[0] for c in self.calls])

    def test_reject_reused_training_depth(self):
        case = cal.read(self.folder / "holdout.json")
        case["height"] = 0.44
        cal.write(self.folder / "holdout.json", case)
        with self.assertRaisesRegex(ValueError, "already used"):
            self.run_suite()
        self.assertEqual(self.calls, [])

    def test_frozen_case_supports_prediction_without_fine_reference(self):
        case = cal.read(EXAMPLE / "cases/dev.json")
        case.pop("observations")
        case.pop("fine")
        case.pop("fine_spacing")
        case.update(
            coarse=str(EXAMPLE / "windows/dev-coarse.npz"),
            window=[0.6, 0.6],
            model=str(ROOT / "models/test02-volume.json"),
        )
        path = self.folder / "case.json"
        cal.write(path, case)
        report = cal.diagnose(path, self.folder / "one", self.state)
        self.assertEqual(report["checks"]["visible_tongue"], "unknown")
        self.assertEqual(report["numerical"], "no_fine_reference")
        with np.load(self.folder / "one/prediction.npz") as result:
            self.assertEqual(len(result["wet_bits"]), 1)
            self.assertEqual(result["level"], self.baseline["level"])
        case["backend"] = "cpu"
        cal.write(path, case)
        with self.assertRaisesRegex(ValueError, "metadata"):
            cal.diagnose(path, self.folder / "bad", self.state)
        case["height"] = 0.9
        cal.write(path, case)
        self.assertEqual(
            cal.diagnose(path, self.folder / "outside", self.state)["status"], "out_of_scope"
        )
