"""Check the no-install reader and the published gauge and splash claims."""

import csv
import json
import runpy
import statistics
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "test02"
CHECK = runpy.run_path(str(DATA / "check_scores.py"))
FRAMES = DATA / "splash" / "frames.csv"


class PublicScoresTest(unittest.TestCase):
    def test_both_readmes_show_the_pooled_ious(self):
        for backend, path in (("CUDA", FRAMES), ("CPU", FRAMES.with_name("frames-cpu.csv"))):
            scores = CHECK["splash_scores"](path)
            for key in (("tank", 0, 80), ("impact", 20, 32)):
                expected = [f"{v:.4f}" for v in scores[key]]
                for name in ("README.md", "README.zh-CN.md"):
                    with self.subTest(key=key, name=name, backend=backend):
                        text = (ROOT / name).read_text(encoding="utf-8").replace("**", "")
                        self.assertTrue(any(
                            line.startswith(f"| {backend} |")
                            and line.endswith("| " + " | ".join(expected) + " |")
                            for line in text.splitlines()
                        ), expected)

    def test_impact_window_includes_both_endpoints(self):
        scores = CHECK["splash_scores"](FRAMES)
        before, after = scores["impact", 20, 32]
        self.assertEqual((round(before, 4), round(after, 4)), (0.1260, 0.1229))
        self.assertLess(after, before)

    def test_summary_matches_archived_data(self):
        summary = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary, CHECK["benchmark_summary"]())
        delta = summary["gauges"]["corrected_vs_coarse"]
        self.assertAlmostEqual(delta["pooled_rmse_reduction_percent"], 27.045287)
        self.assertAlmostEqual(delta["wall_time_delta_s"], 0.231917)

    def test_headlines_and_first_run_in_both_languages(self):
        gauges = CHECK["gauge_summary"](DATA)
        first = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
        methods = ("Coarse", "Corrected")
        medians = " → ".join(f"{gauges['medians'][m]['pooled_cm']:.2f}" for m in methods)
        run_one = " → ".join(f"{100 * first[m]['pooled_rmse_m']:.2f}" for m in methods)
        self.assertNotEqual(medians, run_one)
        for name in ("README.md", "README.zh-CN.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            intro = text.split("<picture>", 1)[0]
            for item in (medians + " cm", "**27%**", "**+0.23 s**", "RTX 4080 SUPER"):
                self.assertIn(item, intro, name)
            for source, expected in (("metrics.json", run_one), ("summary.json", medians)):
                self.assertTrue(any(
                    line.startswith(f"| [{source}]") and expected + " cm" in line
                    for line in text.splitlines()
                ), (name, source))

    def test_chart_shows_each_run_and_column_medians(self):
        with (DATA / "repeats.csv").open(encoding="utf-8", newline="") as f:
            rows = {(r["method"], int(r["run"])): r for r in csv.DictReader(f)}
        expected = []
        for field in ("pooled_cm", "seconds"):
            pairs = [[float(rows[m, i][field]) for m in ("Coarse", "Corrected")]
                     for i in (1, 2, 3)]
            pairs.append([statistics.median(values) for values in zip(*pairs)])
            expected.extend(f"{value:.2f}" for pair in pairs for value in pair)
        chart = ET.parse(ROOT / "docs" / "test02-runs.svg")
        labels = [node.text for node in chart.iter("{http://www.w3.org/2000/svg}text")
                  if node.get("class") == "reading"]
        self.assertEqual(labels, expected)

    def test_gauge_reader_catches_wrong_run_or_units(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            (dest / "repeats.csv").write_bytes((DATA / "repeats.csv").read_bytes())
            first = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
            for field, wrong in (("pooled_rmse_m", 3.78), ("seconds", 5.50)):
                with self.subTest(field=field):
                    changed = dict(first, Corrected={**first["Corrected"], field: wrong})
                    (dest / "metrics.json").write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "differs from run 1 for Corrected"):
                        CHECK["gauge_summary"](dest)

    def test_rejects_incomplete_or_invalid_records(self):
        with FRAMES.open(encoding="utf-8", newline="") as f:
            header, *rows = csv.reader(f)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.csv"

            def rejected(records, error):
                with path.open("w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([header, *records])
                with self.assertRaisesRegex(ValueError, error):
                    CHECK["splash_scores"](path)

            rejected(rows[:-1], "missing frame")
            rejected(rows + rows[:1], "duplicate")
            invalid = rows[0].copy()
            invalid[header.index("tank_intersection")] = "999999"
            rejected([invalid, *rows[1:]], "Invalid tank counts")
            invalid = rows[0].copy()
            invalid[header.index("time_s")] = "0.025"
            rejected([invalid, *rows[1:]], "Unexpected time")


if __name__ == "__main__":
    unittest.main()
