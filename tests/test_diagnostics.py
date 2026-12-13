from itertools import product
import unittest

from quantstress.diagnostics import exception_independence


class ExceptionIndependenceTests(unittest.TestCase):
    def test_exact_p_values_match_enumeration_at_fixed_hit_counts(self):
        for hits in range(2, 8):
            sequences = [flags for flags in product((False, True), repeat=8) if sum(flags) == hits]
            adjacent_counts = [sum(a and b for a, b in zip(flags, flags[1:])) for flags in sequences]
            for flags, n11 in zip(sequences, adjacent_counts):
                result = exception_independence(flags)
                self.assertEqual(result.n11, n11)
                self.assertEqual(result.exact_clustering_p_value, sum(n >= n11 for n in adjacent_counts) / len(sequences))
                self.assertEqual(result.n00 + result.n01 + result.n10 + result.n11, len(flags) - 1)

    def test_sparse_and_degenerate_sequences_are_explicit(self):
        clustered = exception_independence((False, False, True, True, False))
        self.assertEqual((clustered.n00, clustered.n01, clustered.n10, clustered.n11), (1, 1, 1, 1))
        self.assertEqual(clustered.asymptotic_status, "sparse")
        self.assertIsNone(clustered.asymptotic_p_value)
        self.assertEqual(clustered.likelihood_ratio, 0)
        self.assertEqual(clustered.exact_clustering_p_value, .4)
        for sequence in [(), (True,), (False,) * 30, (True,) * 30, (False, False, True)]:
            with self.subTest(sequence=sequence):
                result = exception_independence(sequence)
                self.assertIsNone(result.exact_clustering_p_value)
                self.assertIsNone(result.asymptotic_p_value)
                self.assertEqual(result.asymptotic_status, "degenerate")
        with self.assertRaisesRegex(ValueError, "booleans"):
            exception_independence([0, 1])

    def test_dense_markov_test_keeps_asymptotic_reference(self):
        result = exception_independence((False, False, True, True) * 20 + (False,))
        self.assertEqual((result.n00, result.n01, result.n10, result.n11), (20, 20, 20, 20))
        self.assertEqual(result.asymptotic_status, "available")
        self.assertEqual(result.asymptotic_p_value, 1.0)
