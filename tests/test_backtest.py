import math
from statistics import NormalDist
import unittest

import numpy as np

from quantstress.backtest import kupiec_coverage, walk_forward


class CoverageTests(unittest.TestCase):
    def test_zero_and_all_exceptions_have_analytic_statistics(self):
        zero = kupiec_coverage(0, 100, 0.99)
        all_ = kupiec_coverage(100, 100, 0.99)
        self.assertAlmostEqual(zero.likelihood_ratio, -2 * 100 * math.log(0.99))
        self.assertAlmostEqual(all_.likelihood_ratio, -2 * 100 * math.log(0.01))
        self.assertAlmostEqual(zero.asymptotic_p_value, math.erfc(math.sqrt(zero.likelihood_ratio / 2)))
        self.assertTrue(math.isfinite(all_.asymptotic_p_value))

    def test_exact_expected_rate_has_lr_zero(self):
        result = kupiec_coverage(10, 100, 0.90)
        self.assertAlmostEqual(result.likelihood_ratio, 0)
        self.assertAlmostEqual(result.asymptotic_p_value, 1)

    def test_reference_chi_square_one_survival(self):
        # z^2 has chi-square(1); two-sided normal 1.9599639845 corresponds to 5%.
        statistic = 1.959963984540054 ** 2
        self.assertAlmostEqual(math.erfc(math.sqrt(statistic / 2)), 0.05, places=12)

    def test_tiny_confidence_does_not_lose_complement_precision(self):
        result = kupiec_coverage(5, 10, 1e-18)
        reference = 2 * (10 * math.log(.5) - 5 * math.log(1e-18) - 5 * math.log1p(-1e-18))
        self.assertAlmostEqual(result.likelihood_ratio, reference)
        self.assertTrue(math.isfinite(result.asymptotic_p_value))

    def test_invalid_counts_and_confidence(self):
        for arguments in [(-1, 100, .99), (101, 100, .99), (0, 0, .99), (1.5, 10, .99), (True, 10, .99), (1, 10, 1), (1, 10, float("nan"))]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                kupiec_coverage(*arguments)


class WalkForwardTests(unittest.TestCase):
    def test_current_and_future_values_do_not_change_forecast(self):
        original = np.linspace(-10, 10, 60)
        modified = original.copy()
        modified[35:] = 9999
        before = walk_forward(original, window=20, confidence=.95)
        after = walk_forward(modified, window=20, confidence=.95)
        for left, right in zip(before, after):
            if left.period <= 35:
                self.assertEqual((left.model, left.var, left.expected_shortfall), (right.model, right.var, right.expected_shortfall))
                self.assertEqual(left.training_end_exclusive, left.period)
        self.assertNotEqual(before[-1].var, after[-1].var)

    def test_rolling_window_excludes_current_observation(self):
        results = walk_forward([1, 2, 3, 4, 1000], window=4, confidence=.75)
        historical = results[0]
        self.assertEqual(historical.var, 3)
        self.assertEqual(historical.expected_shortfall, 4)
        self.assertEqual((historical.training_start, historical.training_end_exclusive), (0, 4))
        self.assertTrue(historical.exception)

    def test_exception_is_strict_and_zero_series_stays_zero(self):
        results = walk_forward([0] * 10, window=5)
        self.assertTrue(all(row.var == 0 and row.expected_shortfall == 0 and not row.exception for row in results))

    def test_ewma_uses_prior_loss_after_prediction(self):
        results = walk_forward([1, -1, 3, 5], window=2, confidence=.975, decay=.5)
        ewma = [row for row in results if row.model == "ewma_normal"]
        z = NormalDist().inv_cdf(.975)
        self.assertAlmostEqual(ewma[0].var, z)
        self.assertAlmostEqual(ewma[1].var, math.sqrt(.5 * 1 + .5 * 9) * z)
        self.assertEqual(ewma[1].training_start, 0)

    def test_invalid_inputs(self):
        for losses, kwargs in [([1, 2], {"window": 2}), ([1, 2, 3], {"window": 1}), ([1, float("nan"), 2], {"window": 2}), ([[1, 2], [3, 4], [5, 6]], {"window": 2}), ([1, 2, 3], {"window": 2, "decay": 1})]:
            with self.subTest(losses=losses, kwargs=kwargs), self.assertRaises(ValueError):
                walk_forward(losses, **kwargs)

    def test_final_realized_loss_needs_no_unused_variance_update(self):
        rows = walk_forward([0, 0, 1e200], window=2)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row.exception and row.var == 0 for row in rows))

    def test_unrepresentable_next_variance_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "EWMA variance overflow"):
            walk_forward([0, 0, 1e200, 0], window=2)


if __name__ == "__main__":
    unittest.main()
