"""Checks that the published numbers, the raw runs and the READMEs agree.

The benchmark table in README.md is a claim. These tests derive every cell from
benchmarks/test02/repeats.csv, so a stale or hand-edited table fails CI. Both the
English and the Chinese README are checked, so a translation cannot drift.
"""
import csv
import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST02 = ROOT / "benchmarks" / "test02"
README = ROOT / "README.md"
READMES = {"en": ROOT / "README.md", "zh": ROOT / "README.zh-CN.md"}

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


def readme_texts():
    return {name: path.read_text(encoding="utf-8") for name, path in READMES.items()}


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
            row = (f"| {particles:,} | {med['seconds']:.2f} s | {med['h2']:.2f} cm "
                   f"| {med['h4']:.2f} cm | {med['pooled']:.2f} cm |")
            for name, text in readme_texts().items():
                with self.subTest(readme=name, row=label):
                    self.assertIn(row, text)

    def test_derived_claims_hold(self):
        coarse = medians(self.rows, "Coarse")
        fixed = medians(self.rows, "Corrected")
        control = medians(self.rows, "Cost control")
        fine = medians(self.rows, "Fine")

        saved = (coarse["pooled"] - fixed["pooled"]) / coarse["pooled"] * 100
        claims = [
            f"**{saved:.0f}%**",
            f"**+{fixed['seconds'] - coarse['seconds']:.2f} s**",
            f"**{control['seconds'] - fixed['seconds']:.2f} s**",
            f"**{control['pooled'] - fixed['pooled']:.2f} cm**",
            f"**{fixed['pooled'] - fine['pooled']:.2f} cm**",
            f"**+{fine['seconds'] - fixed['seconds']:.2f} s**",
        ]
        for name, text in readme_texts().items():
            for claim in claims:
                with self.subTest(readme=name, claim=claim):
                    self.assertIn(claim, text)

    def test_readme_links_resolve(self):
        import re
        for name, text in readme_texts().items():
            for target in re.findall(r"\]\(([^)#][^)]*)\)", text):
                if target.startswith(("http://", "https://")):
                    continue
                with self.subTest(readme=name, link=target):
                    self.assertTrue((ROOT / target).exists(), target)

    def test_language_switcher_is_wired_both_ways(self):
        texts = readme_texts()
        self.assertIn("[简体中文](README.zh-CN.md)", texts["en"])
        self.assertIn("[English](README.md)", texts["zh"])

    def test_translations_have_matching_sections(self):
        import re
        texts = readme_texts()
        english = re.findall(r"^## (.+)$", texts["en"], re.M)
        chinese = re.findall(r"^## (.+)$", texts["zh"], re.M)
        self.assertEqual(len(english), len(chinese), (english, chinese))
        self.assertGreaterEqual(len(english), 8)

    def test_chinese_version_is_not_a_stub(self):
        texts = readme_texts()
        self.assertGreater(len(texts["zh"].encode()), 0.5 * len(texts["en"].encode()))

    def test_framework_badge_is_not_advertised(self):
        # The stack is deliberately not promoted on the landing page.
        for name, text in readme_texts().items():
            with self.subTest(readme=name):
                self.assertNotIn("img.shields.io/badge/taichi", text.lower())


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
