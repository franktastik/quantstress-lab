import csv
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from quantstress.volatility_report import analyze_volatility


@unittest.skipUnless(find_spec("arch"), "volatility extra is not installed")
class VolatilityTests(unittest.TestCase):
    def test_recursion_forecasts_before_incorporating_current_loss(self):
        from quantstress.volatility import VolatilityFit, forecast_variances

        model = VolatilityFit(
            "normal", "garch", 100, "converged", "",
            parameters={"omega": .1, "alpha[1]": .2, "beta[1]": .5},
            scale_usd=2, first_variance=.8,
        )
        base = forecast_variances(model, np.array([4., 0., 0.]))
        revised = forecast_variances(model, np.array([4., 8., 50.]))
        np.testing.assert_allclose(base, [.8, 1.3, .75])
        np.testing.assert_allclose(revised, [.8, 1.3, 3.95])

    def test_failed_optimizer_is_recorded_and_cannot_issue_forecasts(self):
        from quantstress.volatility import fit_volatility

        with patch("quantstress.volatility.ZeroMean") as model:
            result = model.return_value.fit.return_value
            result.convergence_flag = 9
            result.optimization_result.message = "Iteration limit reached"
            fit = fit_volatility(np.linspace(-1., 1., 100), "normal", "garch")
        self.assertEqual((fit.status, fit.optimizer_flag, fit.message), ("optimizer_failed", 9, "Iteration limit reached"))
        self.assertIsNone(fit.parameters)
        result.forecast.assert_not_called()

    def test_student_t_es_and_var_use_the_positive_loss_tail(self):
        from scipy.integrate import quad
        from scipy.stats import t
        from quantstress.volatility import VolatilityFit, risk_forecasts

        model = VolatilityFit(
            "student_t", "iid", 100, "converged", "", parameters={"nu": 5.},
            scale_usd=50., first_variance=1.,
        )
        row, = risk_forecasts(model, np.ones(1), np.array([200.]), 0, 0, .99)
        reference = t(df=5, scale=50 * (3 / 5)**.5)
        self.assertAlmostEqual(row.var, reference.ppf(.99), places=8)
        self.assertAlmostEqual(
            row.expected_shortfall, quad(lambda loss: loss * reference.pdf(loss), row.var, np.inf)[0] / .01,
            places=7,
        )
        self.assertTrue(row.exception)

    def test_final_data_do_not_change_fits_selection_or_first_forecasts(self):
        rng = np.random.default_rng(42)
        losses = rng.standard_t(5, 180) * 30
        summary, rows = analyze_volatility(losses, 100, 25)
        shocked = losses.copy()
        shocked[125:] += 1_000
        comparison, updated = analyze_volatility(shocked, 100, 25)
        self.assertIsNotNone(summary["selection"]["selected_innovation"])
        self.assertEqual(summary["selection"], comparison["selection"])
        first = {(w, c, r.model): r for w, c, r in rows if r.period == 125}
        other = {(w, c, r.model): r for w, c, r in updated if r.period == 125}
        self.assertIn((100, .99, "garch"), first)
        self.assertEqual(set(first), set(other))
        for key, forecast in first.items():
            self.assertEqual(forecast.var, other[key].var)
            self.assertEqual(forecast.expected_shortfall, other[key].expected_shortfall)
            self.assertNotEqual(forecast.realized_loss, other[key].realized_loss)

    def test_cli_writes_dated_reports_from_an_offline_return_fixture(self):
        from quantstress.historical import utc_text

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source, manifest, output = root / "source.csv", root / "manifest.json", root / "results"
            first = datetime(2000, 1, 1, tzinfo=timezone.utc)
            dates = [utc_text(first + timedelta(days=i)) for i in range(145)]
            data = np.random.default_rng(12).standard_t(5, len(dates)) * .02
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("timestamp_utc", "asset", "currency", "interval", "value_kind", "value"))
                writer.writerows((date, "TEST", "USD", "1d", "simple_return", value) for date, value in zip(dates, data))
            meta = {
                "schema_version": "1.0", "data_kind": "observed", "input_format": "historical_csv",
                "assets": ["TEST"], "currency": "USD", "interval": "1d", "value_kind": "simple_return",
                "first_observation_utc": dates[0], "last_observation_utc": dates[-1],
                "provider": "Fictional test fixture", "source_url": "https://example.test/fixture.csv",
                "retrieved_at_utc": dates[-1], "permitted_use": "Offline test",
                "license_url": "https://example.test/license", "source_transformations": "None",
                "raw_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            manifest.write_text(json.dumps(meta), encoding="utf-8")
            run = subprocess.run([
                sys.executable, "-m", "quantstress", "volatility", "--source", str(source),
                "--manifest", str(manifest), "--exposure", "TEST=10000", "--fit-periods", "100",
                "--validation-periods", "20", "--output", str(output),
            ], check=True, capture_output=True, text=True)
            summary = json.loads((output / "volatility-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(run.stdout)["timeline"], summary["timeline"])
            self.assertEqual(summary["timeline"]["calibration_end_utc"], dates[99])
            self.assertEqual(summary["timeline"]["first_evaluation_utc"], dates[120])
            self.assertEqual(len(summary["sensitivity"]), 4)
            with (output / "volatility-forecasts.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual(min(row["realization_utc"] for row in rows), dates[120])
            self.assertEqual(min(row["forecast_origin_utc"] for row in rows), dates[119])
            self.assertIn("The ES column on hit days is descriptive.", (output / "volatility-report.md").read_text())
