import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from quantrisk.margin import IsolatedPosition

from quantstress.path_stress import MarketStep, funding_breach_example, trace_position
from quantstress.path_stress_report import simulated_marks, wilson_interval


class PathStressTests(unittest.TestCase):
    def test_hand_calculated_funding_breach_and_absorbing_path(self):
        position, events = funding_breach_example()
        result = trace_position(position, events)
        self.assertEqual(result.liquidation_step, 2)
        entry, first, second = result.valuations
        self.assertEqual(entry.risk.leverage, 5)
        self.assertEqual(entry.risk.equity, 200)
        self.assertEqual(entry.risk.maintenance_required, 50)
        self.assertEqual(first.funding_cash_paid, 10)
        self.assertEqual(first.risk.unrealized_pnl, -50)
        self.assertEqual(first.risk.equity, 140)
        self.assertEqual(first.risk.maintenance_required, 47.5)
        self.assertAlmostEqual(first.risk.liquidation_price, 810 / .95)
        self.assertEqual(second.cumulative_funding_paid, 20)
        self.assertEqual(second.risk.equity, 40)
        self.assertEqual(second.risk.maintenance_required, 43)
        self.assertAlmostEqual(second.risk.liquidation_price, 820 / .95)

        unfunded = trace_position(position, (replace(step, funding_rate=0) for step in events))
        self.assertIsNone(unfunded.liquidation_step)
        self.assertEqual(unfunded.valuations[2].risk.equity, 60)
        self.assertEqual(len(unfunded.valuations), 4)

    def test_short_receives_positive_funding_and_pays_negative_funding(self):
        position = IsolatedPosition("SHORT", -2, 100, 50, .05, funding_paid=1, fees_paid=2)
        result = trace_position(position, [MarketStep(110, 100, .01), MarketStep(115, 100, -.01)])
        self.assertEqual([row.cumulative_funding_paid for row in result.valuations], [1, -1, 1])
        self.assertEqual([row.risk.equity for row in result.valuations], [47, 29, 17])
        self.assertIsNone(result.liquidation_step)

    def test_equality_and_already_breached_entry(self):
        position = IsolatedPosition("LONG", 1, 1000, 240, .05)
        hit = trace_position(position, [MarketStep(800, 810, 0)])
        self.assertEqual(hit.liquidation_step, 1)
        self.assertEqual(hit.valuations[1].risk.equity, 40)
        self.assertEqual(hit.valuations[1].risk.maintenance_required, 40)
        entry = trace_position(replace(position, collateral=40), [MarketStep(900, 920, .01)])
        self.assertEqual(entry.liquidation_step, 0)
        self.assertEqual(len(entry.valuations), 1)

    def test_invalid_steps_are_rejected(self):
        for values in [(0, 1, 0), (1, -1, 0), (1, 1, float("nan")), (1, 1, True), (float("inf"), 1, 0)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                MarketStep(*values)

    def test_seeded_paths_pair_shocks_and_have_correlated_innovations(self):
        baseline, gap = simulated_marks(seed=42, paths=2_000, steps=8)
        repeated, _ = simulated_marks(seed=42, paths=2_000, steps=8)
        np.testing.assert_array_equal(baseline, repeated)
        np.testing.assert_array_equal(baseline[:, :3, :], gap[:, :3, :])
        np.testing.assert_allclose(gap[:, 3:, :] / baseline[:, 3:, :], np.broadcast_to([.88, .84], gap[:, 3:, :].shape))
        increments = np.diff(np.log(baseline), axis=1).reshape(-1, 2)
        self.assertAlmostEqual(float(np.corrcoef(increments.T)[0, 1]), .7, delta=.025)
        self.assertTrue(np.all(gap > 0))
        for kwargs in ({"seed": True}, {"paths": 0}, {"steps": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulated_marks(**({"seed": 42, "paths": 2, "steps": 8} | kwargs))

    def test_wilson_interval_matches_reference_and_boundary_cases(self):
        low, high = wilson_interval(2, 25)
        self.assertAlmostEqual(low, .02222, places=4)
        self.assertAlmostEqual(high, .24966, places=4)
        low, high = wilson_interval(0, 25)
        self.assertEqual(low, 0)
        self.assertGreater(high, 0)
        low, high = wilson_interval(25, 25)
        self.assertLess(low, 1)
        self.assertEqual(high, 1)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)

    def test_cli_writes_an_offline_case_and_reconcilable_path_counts(self):
        with tempfile.TemporaryDirectory() as output:
            process = subprocess.run([
                sys.executable, "-m", "quantstress", "path-stress",
                "--seed", "42", "--paths", "80", "--steps", "12", "--output", output,
            ], check=True, capture_output=True, text=True)
            directory = Path(output)
            cli = json.loads(process.stdout)
            expected = {"path-summary.json", "hand-calculated-case.json", "path-outcomes.csv", "path-report.md"}
            self.assertEqual({file.name for file in directory.iterdir()}, expected)
            case = json.loads((directory / "hand-calculated-case.json").read_text())
            self.assertEqual(case["funded"]["liquidation_step"], 2)
            self.assertIsNone(case["no_funding_control"]["liquidation_step"])
            self.assertEqual(cli["data_kind"], "synthetic_hypothetical")
            with (directory / "path-outcomes.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for name, metrics in cli["scenarios"].items():
                scenario = [row for row in rows if row["scenario"] == name]
                self.assertEqual(len(scenario), 80)
                pairs = [(bool(row["SYNTH_BTC_breach_step"]), bool(row["SYNTH_ETH_breach_step"])) for row in scenario]
                self.assertEqual(metrics["any"]["breaches"], sum(any(row) for row in pairs))
                self.assertEqual(metrics["both"]["breaches"], sum(all(row) for row in pairs))
            self.assertGreater(cli["scenarios"]["joint_gap"]["any"]["breaches"], 0)
