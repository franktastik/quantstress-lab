import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from quantstress.report import run_experiment
from quantstress.scenarios import EXPOSURES_USD, generate_scenarios


class ScenarioTests(unittest.TestCase):
    def test_seed_reproducibility_and_different_seed(self):
        first = generate_scenarios(100, 42)
        second = generate_scenarios(100, 42)
        third = generate_scenarios(100, 43)
        np.testing.assert_array_equal(first.returns, second.returns)
        self.assertFalse(np.array_equal(first.returns, third.returns))

    def test_finite_positively_correlated_shocks_and_loss_sign(self):
        scenarios = generate_scenarios(20_000, 42)
        self.assertTrue(np.all(np.isfinite(scenarios.returns)))
        self.assertTrue(np.all(scenarios.returns >= -1))
        corr = np.corrcoef(scenarios.returns.T)
        self.assertGreater(float(corr[0, 1]), .55)
        self.assertLess(float(corr[0, 1]), .80)
        np.testing.assert_allclose(scenarios.losses(), -(scenarios.returns @ np.asarray(EXPOSURES_USD)))

    def test_invalid_generation_arguments(self):
        for kwargs in [{"periods": 1}, {"periods": True}, {"seed": -1}, {"degrees_of_freedom": 2}, {"degrees_of_freedom": float("inf")}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_scenarios(**kwargs)


class ReportTests(unittest.TestCase):
    def test_report_outputs_are_consistent_and_reproducible(self):
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            summary = run_experiment(first_dir, periods=100, window=40, seed=7, confidence=.95)
            other = run_experiment(second_dir, periods=100, window=40, seed=7, confidence=.95)
            self.assertEqual(summary, other)
            self.assertEqual(summary["data_kind"], "synthetic")
            self.assertAlmostEqual(summary["nominal_rolling_tail_observations"], 2)
            expected_files = {"summary.json", "forecasts.csv", "returns.csv", "report.md"}
            self.assertEqual({p.name for p in Path(first_dir).iterdir()}, expected_files)
            for name in expected_files:
                self.assertEqual((Path(first_dir) / name).read_bytes(), (Path(second_dir) / name).read_bytes())
            with (Path(first_dir) / "forecasts.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 60 * 3)
            self.assertTrue(all(int(row["training_end_exclusive"]) == int(row["period"]) for row in rows))
            self.assertTrue(all(model["observations"] == 60 for model in summary["models"]))
            self.assertEqual(json.loads((Path(first_dir) / "summary.json").read_text()), json.loads(json.dumps(summary)))

    def test_cli_writes_a_report(self):
        with tempfile.TemporaryDirectory() as target:
            process = subprocess.run([sys.executable, "-m", "quantstress", "run", "--seed", "42", "--periods", "40", "--window", "20", "--output", target], text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(process.stdout)["data_kind"], "synthetic")
            self.assertTrue((Path(target) / "report.md").is_file())


if __name__ == "__main__":
    unittest.main()
