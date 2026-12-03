"""Impact evidence uses measured arrival times, the same frame support, and a fixed reference."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from physicalai_engine import calibration as cal
    from physicalai_engine.impact import (
        Frame,
        arrival_history,
        diagnose_phase,
        first_arrival,
        pair_metrics,
    )

    HAVE_REPLAY = True
except ImportError:
    HAVE_REPLAY = False

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmarks/test02/calibration/cases"


@unittest.skipUnless(HAVE_REPLAY, "install the replay extra")
class ImpactTests(unittest.TestCase):
    def test_iou_and_count_ceiling(self):
        a = np.arange(150) < 108
        b = (np.arange(150) >= 107) & (np.arange(150) < 121)
        m = pair_metrics(a, b)
        self.assertEqual(m["iou"], 1 / 121)
        self.assertEqual(m["count_ceiling"], 14 / 108)
        self.assertIsNone(pair_metrics(a & False, b & False)["count_ceiling"])
        self.assertEqual(pair_metrics(a, b & False)["count_ceiling"], 0)

    def test_censored_missing_and_transient_arrival(self):
        self.assertIsNone(first_arrival(np.array([1.0, 1.0, 0.0]), 0.5))
        self.assertIsNone(first_arrival(np.array([0.0, 1.0, 0.0]), 0.5))
        self.assertEqual(first_arrival(np.array([0.0, 0.5, 0.6]), 0.5), 1)
        for times in ([0.5, 0.525], [0, 0.025, 0.075]):
            self.assertIsNone(
                arrival_history(SimpleNamespace(time=np.array(times)), 0.025, times[-1])
            )

    def test_phase_shift_restores_timing_only_on_matching_pairs(self):
        # At coarse frame i the event age equals fine frame i+1. The last coarse frame is excluded.
        frames = []
        part = dict(count=0, litres=0.0, centre=[None] * 3, p10=[None] * 3, p90=[None] * 3)
        for i in range(5):
            mask = np.arange(6) == i
            frames.append(
                Frame(
                    dict(coarse=mask, corrected=mask, fine=np.arange(6) == i - 1),
                    dict(coarse=part, fine=part),
                )
            )
        t = np.arange(5) * 0.025
        c = np.array([0, 1, 1, 1, 1])
        f = np.array([0, 0, 1, 1, 1])
        gates = dict(min_frames=3, min_impact_iou=0.15)
        d, rows = diagnose_phase(t, frames, c, f, 0.025, gates)
        self.assertEqual(d["finding"], "local_overlap_recovers_after_alignment")
        self.assertEqual(d["primary_lag_frames"], 1)
        cmp = d["comparisons"]["1"]
        self.assertEqual(cmp["paired_frames"], 4)
        self.assertEqual(cmp["fixed"]["corrected_iou"], 0.0)
        self.assertEqual(cmp["event"]["corrected_iou"], 1.0)
        self.assertEqual(cmp["event"]["raw_centroid_pairs"], 0)
        self.assertEqual(
            [
                r["coarse_s"]
                for r in rows
                if r["source"] == "coarse" and r["lag_frames"] == 1 and r["clock"] == "fixed"
            ],
            [
                r["coarse_s"]
                for r in rows
                if r["source"] == "coarse" and r["lag_frames"] == 1 and r["clock"] == "event"
            ],
        )
        self.assertEqual(
            diagnose_phase(t, frames, None, f, 0.025, gates)[0]["finding"],
            "insufficient_event_evidence",
        )
        self.assertEqual(
            diagnose_phase(t, frames, c, f, 0.025, dict(gates, min_frames=5))[0]["finding"],
            "insufficient_event_evidence",
        )

    def test_frozen_local_failure_keeps_original_gate_and_detects_sensitivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            r = cal.diagnose(CASES / "failure-050-b.json", out / "report", out / "policy")
            self.assertEqual(r["checks"]["numerical_overlap"], "suspect")
            self.assertEqual(r["checks"]["physical_projection"], "insufficient_evidence")
            phase = r["impact_diagnosis"]
            self.assertEqual(phase["finding"], "local_mismatch_persists_after_alignment")
            self.assertTrue(phase["event_definition_changes_lag"])
            self.assertEqual(phase["events_by_litre"]["1.0"]["fine_minus_coarse_frames"], 2)
            self.assertEqual(phase["primary_lag_frames"], -1)
            self.assertEqual(phase["comparisons"]["-1"]["paired_frames"], 12)
            self.assertAlmostEqual(
                phase["comparisons"]["-1"]["event"]["corrected_iou"], 0.05316973415
            )
            self.assertEqual(
                r["paired_iou"]["impact_iou"]["corrected"],
                phase["comparisons"]["0"]["fixed"]["corrected_iou"],
            )
            self.assertTrue((out / "report/arrival.csv").is_file())
            self.assertFalse((out / "policy").exists())
