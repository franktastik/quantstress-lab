import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from quantstress.historical import load_historical, utc_text
from quantstress.report import run_historical_experiment


# Invented test values and dates exercise the observed-data schema offline.
FIXTURE = Path(__file__).parent / "fixtures" / "historical_prices.csv"


class HistoricalTests(unittest.TestCase):
    def setUp(self):
        target = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(target)
        self.source = self.root / "source.csv"
        self.manifest = self.root / "manifest.json"
        self.prices = FIXTURE.read_text(encoding="utf-8")
        self.metadata = {
            "schema_version": "1.0", "data_kind": "observed",
            "input_format": "historical_csv", "assets": ["TEST_A", "TEST_B"],
            "currency": "USD", "interval": "1d", "value_kind": "price",
            "first_observation_utc": "2000-01-01T00:00:00Z",
            "last_observation_utc": "2000-01-05T00:00:00Z",
            "provider": "Test fixture", "source_url": "https://example.test/fixture.csv",
            "retrieved_at_utc": "2000-01-06T00:00:00Z",
            "permitted_use": "Offline fictional test fixture", "license_url": "https://example.test/license",
            "source_transformations": "None",
        }

    def prepare(self, contents, **overrides):
        raw = contents.encode("utf-8")
        self.source.write_bytes(raw)
        self.manifest.write_text(json.dumps({
            **self.metadata, "raw_sha256": hashlib.sha256(raw).hexdigest(), **overrides,
        }), encoding="utf-8")

    def load(self):
        return load_historical(self.source, self.manifest)

    def run_report(self, output):
        return run_historical_experiment(
            self.root / output, source=self.source, manifest=self.manifest,
            exposures={"TEST_B": -1000, "TEST_A": 1000}, window=2,
        )

    def read_forecasts(self, output):
        with (self.root / output / "forecasts.csv").open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_adjacent_prices_produce_returns_at_the_later_close(self):
        self.prepare(self.prices)
        history = self.load()
        self.assertEqual(history.assets, ("TEST_A", "TEST_B"))
        np.testing.assert_allclose(history.returns[:2], [[.1, -.1], [-.1, .2]])
        self.assertEqual(utc_text(history.realized_at[0]), "2000-01-02T00:00:00Z")

    def test_decimal_returns_keep_first_timestamp_and_allow_total_loss(self):
        returns = self.prices.replace(",price,", ",simple_return,")
        lines = returns.splitlines()
        contents = "\n".join([lines[0], *(line.rsplit(",", 1)[0] + ",-1" for line in lines[1:])])
        self.prepare(contents, value_kind="simple_return")
        history = self.load()
        self.assertEqual(utc_text(history.realized_at[0]), "2000-01-01T00:00:00Z")
        np.testing.assert_array_equal(history.returns, -np.ones((5, 2)))
        self.prepare(contents.replace(",-1", ",-1.1", 1), value_kind="simple_return")
        with self.assertRaisesRegex(ValueError, "invalid simple_return"):
            self.load()

    def test_bad_values_and_inconsistent_metadata_fail(self):
        examples = [
            (",nan", "invalid price"), (",inf", "invalid price"), (",0", "invalid price"),
            (",", "missing or invalid numeric value"), (",-10", "invalid price"),
            (",20,extra", "expected 6 fields"), (",\"100", "malformed CSV"),
        ]
        for value, error in examples:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, error):
                self.prepare(self.prices.replace(",100", value, 1))
                self.load()
        for currency, interval, kind in [("EUR", "1d", "price"), ("USD", "1h", "price"), ("USD", "1d", "simple_return")]:
            with self.subTest(currency=currency, interval=interval, kind=kind), self.assertRaisesRegex(ValueError, "differs from the manifest"):
                self.prepare(self.prices.replace(",USD,1d,price,", f",{currency},{interval},{kind},", 1))
                self.load()

    def test_duplicate_unsorted_missing_and_misaligned_rows_fail(self):
        lines = self.prices.splitlines()
        bad_rows = [
            lines[:2] + [lines[1]] + lines[2:],
            [lines[0], lines[3], lines[4], lines[1], lines[2], *lines[5:]],
            lines[:3] + lines[5:],
            lines[:2] + lines[3:],
            lines[:-1],
            lines + [lines[-1]],
        ]
        for rows in bad_rows:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "expected|missing observation"):
                self.prepare("\n".join(rows))
                self.load()
        self.prepare(self.prices.replace("00:00:00Z", "00:00:00+01:00", 1))
        with self.assertRaisesRegex(ValueError, "expected a UTC timestamp"):
            self.load()

    def test_hash_and_observed_provenance_are_required(self):
        self.prepare(self.prices, raw_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load()
        self.prepare(self.prices, data_kind="synthetic")
        with self.assertRaisesRegex(ValueError, "observed"):
            self.load()
        self.prepare(self.prices, provider="")
        with self.assertRaisesRegex(ValueError, "provider"):
            self.load()

    def test_coinmetrics_day_labels_become_following_midnight(self):
        raw = "time,Extra,PriceUSD\n1999-12-31,,\n2000-01-01,,100\n2000-01-02,,110\n2000-01-03,,99\n"
        options = {
            "input_format": "coinmetrics_btc_daily", "assets": ["BTC"],
            "first_observation_utc": "2000-01-02T00:00:00Z",
            "last_observation_utc": "2000-01-04T00:00:00Z",
        }
        self.prepare(raw, **options)
        history = self.load()
        self.assertEqual(utc_text(history.realized_at[0]), "2000-01-03T00:00:00Z")
        np.testing.assert_allclose(history.returns[:, 0], [.1, -.1])
        self.prepare(raw.replace("2000-01-03", "2000-01-02"), **options)
        with self.assertRaisesRegex(ValueError, "duplicate or unsorted"):
            self.load()
        self.prepare(raw.replace("2000-01-02,,110\n", ""), **options)
        with self.assertRaisesRegex(ValueError, "check gaps"):
            self.load()

    def test_cli_and_dated_report_with_current_and_future_prices_changed(self):
        self.prepare(self.prices)
        result = subprocess.run([
            sys.executable, "-m", "quantstress", "historical",
            "--source", str(self.source), "--manifest", str(self.manifest),
            "--exposure", "TEST_A=1000", "--exposure", "TEST_B=-1000",
            "--window", "2", "--output", str(self.root / "first"),
        ], check=True, text=True, capture_output=True)
        self.assertEqual(json.loads(result.stdout)["data_kind"], "observed")
        baseline = self.read_forecasts("first")
        self.assertEqual(len(baseline), 6)
        self.assertEqual(baseline[0]["forecast_origin_utc"], "2000-01-03T00:00:00Z")
        self.assertEqual(baseline[0]["realization_utc"], "2000-01-04T00:00:00Z")
        with (self.root / "first" / "returns.csv").open(newline="", encoding="utf-8") as handle:
            self.assertEqual(next(csv.DictReader(handle))["period_start_utc"], "2000-01-01T00:00:00Z")

        shocked = self.prices.replace("2000-01-04T00:00:00Z,TEST_A,USD,1d,price,99",
                                      "2000-01-04T00:00:00Z,TEST_A,USD,1d,price,49")
        self.prepare(shocked.replace(",98\n", ",83\n"))
        self.run_report("second")
        revised = self.read_forecasts("second")
        for original, changed in zip(baseline[:3], revised[:3], strict=True):
            self.assertEqual(original["var"], changed["var"])
            self.assertEqual(original["expected_shortfall"], changed["expected_shortfall"])
            self.assertAlmostEqual(float(changed["realized_loss"]), 1000 * (1 - 49 / 99))
            self.assertNotEqual(original["realized_loss"], changed["realized_loss"])

    def test_report_checks_exposures_and_preserves_input_files(self):
        self.prepare(self.prices)
        with self.assertRaisesRegex(ValueError, "one finite signed USD exposure"):
            run_historical_experiment(
                self.root / "incomplete", source=self.source, manifest=self.manifest,
                exposures={"TEST_A": 1000}, window=2,
            )
        self.source.rename(self.root / "returns.csv")
        with self.assertRaisesRegex(ValueError, "input would be overwritten"):
            run_historical_experiment(
                self.root, source=self.root / "returns.csv", manifest=self.manifest,
                exposures={"TEST_A": 1000, "TEST_B": 1000}, window=2,
            )
        self.assertEqual((self.root / "returns.csv").read_text(encoding="utf-8"), self.prices)
