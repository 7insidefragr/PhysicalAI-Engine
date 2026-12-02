"""Checks that the published numbers, the raw runs and the README agree.

The benchmark table in README.md is a claim. These tests derive every cell from
benchmarks/test02/repeats.csv, so a stale or hand-edited table fails CI.
"""
import csv
import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST02 = ROOT / "benchmarks" / "test02"
README = ROOT / "README.md"

# README row label -> (repeats.csv method, particle count)
ROWS = {
    "Coarse SPH, 55 mm": ("Coarse", 3960),
    "Coarse SPH + correction": ("Corrected", 3960),
    "Cost control, 53 mm": ("Cost control", 4370),
    "Fine SPH, 36.67 mm": ("Fine", 13365),
}


def load_repeats():
    with (TEST02 / "repeats.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_metrics():
    return json.loads((TEST02 / "metrics.json").read_text(encoding="utf-8"))


def load_readme():
    return README.read_text(encoding="utf-8")


def medians(rows, method):
    subset = [r for r in rows if r["method"] == method]
    return {
        "seconds": statistics.median(float(r["seconds"]) for r in subset),
        "h2": statistics.median(float(r["h2_cm"]) for r in subset),
        "h4": statistics.median(float(r["h4_cm"]) for r in subset),
        "pooled": statistics.median(float(r["pooled_cm"]) for r in subset),
    }


class RawDataTest(unittest.TestCase):
    def setUp(self):
        self.rows = load_repeats()

    def test_three_repeats_per_method(self):
        for method in {m for m, _ in ROWS.values()}:
            self.assertEqual(len([r for r in self.rows if r["method"] == method]), 3)

    def test_every_run_improves_pooled_error(self):
        for run in ("1", "2", "3"):
            coarse = next(r for r in self.rows if r["run"] == run and r["method"] == "Coarse")
            fixed = next(r for r in self.rows if r["run"] == run and r["method"] == "Corrected")
            self.assertLess(float(fixed["pooled_cm"]), float(coarse["pooled_cm"]))

    def test_metrics_json_matches_first_run(self):
        metrics, first = load_metrics(), self.rows[0]
        self.assertEqual(first["method"], "Coarse")
        self.assertAlmostEqual(metrics["Coarse"]["seconds"], float(first["seconds"]), places=6)
        self.assertAlmostEqual(metrics["Coarse"]["h2_rmse_m"] * 100, float(first["h2_cm"]), places=4)
        self.assertAlmostEqual(metrics["Coarse"]["h4_rmse_m"] * 100, float(first["h4_cm"]), places=4)

    def test_particle_counts_match_metrics(self):
        metrics = load_metrics()
        for label, (method, particles) in ROWS.items():
            self.assertEqual(metrics[method]["fluid_particles"], particles, label)


class ReadmeSyncTest(unittest.TestCase):
    def setUp(self):
        self.rows = load_repeats()
        self.readme = load_readme()

    def test_every_table_cell_is_the_median_of_three_runs(self):
        for label, (method, particles) in ROWS.items():
            med = medians(self.rows, method)
            with self.subTest(row=label):
                self.assertIn(f"| {label} | {particles:,} |", self.readme)
                self.assertIn(f"{med['seconds']:.2f} s", self.readme)
                self.assertIn(f"{med['h2']:.2f} cm", self.readme)
                self.assertIn(f"{med['h4']:.2f} cm", self.readme)
                self.assertIn(f"{med['pooled']:.2f} cm", self.readme)

    def test_derived_claims_hold(self):
        coarse = medians(self.rows, "Coarse")
        fixed = medians(self.rows, "Corrected")
        control = medians(self.rows, "Cost control")
        fine = medians(self.rows, "Fine")

        saved = (coarse["pooled"] - fixed["pooled"]) / coarse["pooled"] * 100
        self.assertIn(f"**{saved:.0f}%**", self.readme)

        self.assertIn(f"**+{fixed['seconds'] - coarse['seconds']:.2f} s**", self.readme)
        self.assertIn(f"**{control['seconds'] - fixed['seconds']:.2f} s faster**", self.readme)
        self.assertIn(f"{control['pooled'] - fixed['pooled']:.2f} cm more accurate**", self.readme)
        self.assertIn(f"**{fixed['pooled'] - fine['pooled']:.2f} cm more accurate**", self.readme)
        self.assertIn(f"**+{fine['seconds'] - fixed['seconds']:.2f} s**", self.readme)

    def test_readme_links_resolve(self):
        import re
        for target in re.findall(r"\]\(([^)#][^)]*)\)", self.readme):
            if target.startswith(("http://", "https://")):
                continue
            with self.subTest(link=target):
                self.assertTrue((ROOT / target).exists(), target)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.model = json.loads((ROOT / "models" / "test02.json").read_text(encoding="utf-8"))

    def test_schema(self):
        self.assertEqual(len(self.model["features"]), 5)
        for key in ("mean", "scale", "weights"):
            self.assertEqual(len(self.model[key]), 5, key)
        self.assertIsInstance(self.model["bias"], float)

    def test_trained_for_the_reported_spacing(self):
        self.assertAlmostEqual(self.model["spacing"], 0.055)

    def test_training_depths_exclude_the_held_out_case(self):
        self.assertEqual(self.model["training_heights"], [0.44, 0.66])
        self.assertNotIn(0.55, self.model["training_heights"])

    def test_scales_are_positive(self):
        self.assertTrue(all(s > 0 for s in self.model["scale"]))


if __name__ == "__main__":
    unittest.main()
