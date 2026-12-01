"""Acceptance tests for src/probability_gate.py.

Covers the checks required by the experiment spec §8:
1. entropy endpoints and bounds for K=3 and K=4;
2. option/action correspondence survives arbitrary returned ordering, and
   missing/duplicate/invalid values are rejected;
3. the two coverage endpoints are exactly pure-conventional / pure-typed;
4. identical inputs + threshold + RNG seed reproduce the same gate decisions,
   with deterministic tie handling.

Run: ``python3 -m unittest src/test_probability_gate.py -v``
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from probability_gate import (  # noqa: E402
    ProbabilityError,
    apply_gate,
    argmax_within,
    coverage_at,
    gate_select,
    keeps_typed,
    normalized_entropy,
    one_minus_pmax,
    random_fallback_mask,
    threshold_for_coverage,
    validate_probabilities,
)

PHASES = ["phase_0", "phase_1", "phase_2", "phase_3"]


class TestEntropy(unittest.TestCase):
    def test_degenerate_is_zero(self):
        self.assertAlmostEqual(normalized_entropy([1.0, 0.0, 0.0]), 0.0, places=12)

    def test_uniform_is_one(self):
        for k in (3, 4):
            with self.subTest(k=k):
                self.assertAlmostEqual(normalized_entropy([1.0 / k] * k), 1.0, places=12)

    def test_bounded_and_finite(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            k = int(rng.integers(2, 5))
            p = rng.random(k)
            p /= p.sum()
            u = normalized_entropy(p.tolist())
            self.assertTrue(math.isfinite(u))
            self.assertGreaterEqual(u, 0.0)
            self.assertLessEqual(u, 1.0)

    def test_single_option_has_zero_entropy(self):
        self.assertEqual(normalized_entropy({"phase_0": 1.0}), 0.0)

    def test_zero_probabilities_do_not_produce_nan(self):
        # ln(2)/ln(3): a solid 50/50 split over three listed options is not
        # "maximally uncertain" once normalized by log K.
        self.assertAlmostEqual(normalized_entropy([0.5, 0.5, 0.0]), math.log(2) / math.log(3), places=12)

    def test_normalization_does_not_remove_support_dependence(self):
        # Documented caveat: dividing by log K does NOT make the same effective
        # distribution comparable across different K.  (0.5, 0.5) with unused
        # slots scores ln2/ln3 when K=3 but ln2/ln4 when K=4.
        # => control thresholds must be calibrated per K (or per junction), and
        #    Predict results must report K explicitly rather than pooling.
        u3 = normalized_entropy([0.5, 0.5, 0.0])
        u4 = normalized_entropy([0.5, 0.5, 0.0, 0.0])
        self.assertAlmostEqual(u3, math.log(2) / math.log(3), places=12)
        self.assertAlmostEqual(u4, 0.5, places=12)
        self.assertNotAlmostEqual(u3, u4, places=3)
        # A uniform distribution is 1.0 for every K, which is the property the
        # normalization does buy.
        for k in (2, 3, 4, 7):
            self.assertAlmostEqual(normalized_entropy([1.0 / k] * k), 1.0, places=12)


class TestValidation(unittest.TestCase):
    def test_returned_order_is_mapped_to_canonical_order(self):
        returned = {"phase_2": 0.1, "phase_0": 0.6, "phase_1": 0.3}
        got = validate_probabilities(returned, PHASES[:3])
        self.assertEqual(list(got), ["phase_0", "phase_1", "phase_2"])
        self.assertEqual(got["phase_0"], 0.6)

    def test_sequence_mapping_uses_expected_options(self):
        got = validate_probabilities([0.6, 0.3, 0.1], PHASES[:3])
        self.assertEqual(got["phase_0"], 0.6)
        self.assertEqual(got["phase_2"], 0.1)

    def test_missing_option_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities({"phase_0": 0.5, "phase_1": 0.5}, PHASES[:3])

    def test_extra_option_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities(
                {"phase_0": 0.4, "phase_1": 0.3, "phase_2": 0.2, "phase_9": 0.1},
                PHASES[:3],
            )

    def test_duplicate_expected_options_raise(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities([0.5, 0.5], ["A", "A"])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities([0.5, 0.5], PHASES[:3])

    def test_nan_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities([float("nan"), 0.5, 0.5], PHASES[:3])

    def test_inf_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities([float("inf"), 0.0, 0.0], PHASES[:3])

    def test_negative_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities([-0.1, 0.6, 0.5], PHASES[:3])

    def test_bad_sum_raises(self):
        with self.assertRaises(ProbabilityError):
            validate_probabilities([0.5, 0.3, 0.1], PHASES[:3])

    def test_tolerance_accepts_rounded_sums(self):
        got = validate_probabilities([0.334, 0.333, 0.333], PHASES[:3])
        self.assertEqual(len(got), 3)

    def test_varying_k_is_allowed(self):
        # CAR_AV=0 style: a two-option decision must validate against two options.
        got = validate_probabilities({"TRAIN": 0.4, "SWISSMETRO": 0.6}, ["TRAIN", "SWISSMETRO"])
        self.assertEqual(set(got), {"TRAIN", "SWISSMETRO"})


class TestScores(unittest.TestCase):
    def test_one_minus_pmax(self):
        self.assertAlmostEqual(one_minus_pmax([0.7, 0.2, 0.1]), 0.3, places=12)
        self.assertAlmostEqual(one_minus_pmax([1.0, 0.0, 0.0]), 0.0, places=12)


class TestGate(unittest.TestCase):
    def test_endpoints_are_exact(self):
        u = [0.1, 0.5, 0.9, 0.99]
        tau0 = threshold_for_coverage(u, 0.0)
        tau1 = threshold_for_coverage(u, 1.0)
        self.assertEqual(tau0, float("-inf"))
        self.assertEqual(tau1, float("inf"))
        self.assertEqual(coverage_at(u, tau0), 0.0)
        self.assertEqual(coverage_at(u, tau1), 1.0)
        self.assertEqual(gate_select("typed", "base", 0.0, tau0), ("base", "fallback"))
        self.assertEqual(gate_select("typed", "base", 1.0, tau1), ("typed", "typed"))

    def test_tie_keeps_typed(self):
        self.assertTrue(keeps_typed(0.7, 0.7))
        self.assertEqual(gate_select("typed", "base", 0.7, 0.7), ("typed", "typed"))

    def test_threshold_is_an_observed_value(self):
        u = [0.2, 0.4, 0.6, 0.8, 1.0]
        tau = threshold_for_coverage(u, 0.5)
        self.assertIn(tau, u)

    def test_realized_coverage_can_exceed_target_under_ties(self):
        u = [0.5] * 10 + [0.1] * 10
        tau = threshold_for_coverage(u, 0.25)
        self.assertEqual(coverage_at(u, tau), 0.5)  # tie-safe, documented behaviour

    def test_empty_sample_raises(self):
        with self.assertRaises(ValueError):
            threshold_for_coverage([], 0.5)
        with self.assertRaises(ValueError):
            coverage_at([], 0.5)

    def test_nan_uncertainty_raises(self):
        with self.assertRaises(ValueError):
            threshold_for_coverage([0.1, float("nan")], 0.5)


class TestReproducibility(unittest.TestCase):
    def test_gate_is_deterministic(self):
        rng = np.random.default_rng(7)
        p = rng.random(4)
        p /= p.sum()
        u = normalized_entropy(p.tolist())
        tau = 0.8
        first = [gate_select(i, 0, u, tau) for i in range(1, 20)]
        second = [gate_select(i, 0, u, tau) for i in range(1, 20)]
        self.assertEqual(first, second)

    def test_random_mask_reproducible_and_matched(self):
        a = random_fallback_mask(1000, 0.3, np.random.default_rng(11))
        b = random_fallback_mask(1000, 0.3, np.random.default_rng(11))
        self.assertTrue(np.array_equal(a, b))
        # fallback rate should be close to the requested 0.3
        self.assertAlmostEqual(1.0 - a.mean(), 0.3, delta=0.05)

    def test_random_mask_rejects_bad_rate(self):
        with self.assertRaises(ValueError):
            random_fallback_mask(10, 1.5, np.random.default_rng(0))

    def test_apply_gate_matches_coverage(self):
        u = [0.1, 0.2, 0.3, 0.4]
        tau = 0.3
        mask = apply_gate(u, tau)
        self.assertEqual(list(mask), [True, True, True, False])
        self.assertAlmostEqual(mask.mean(), coverage_at(u, tau))


class TestArgmaxWithin(unittest.TestCase):
    def test_restricted_to_offered_set(self):
        scores = {"phase_0": 5.0, "phase_1": 9.0, "phase_2": 1.0}
        # phase_1 has the largest pressure but is not offered by the typed API.
        self.assertEqual(argmax_within(scores, ["phase_0", "phase_2"]), "phase_0")

    def test_deterministic_tie_break(self):
        scores = {"phase_2": 1.0, "phase_0": 1.0, "phase_1": 0.5}
        picks = {argmax_within(scores, ["phase_0", "phase_2"]) for _ in range(20)}
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks.pop(), "phase_0")

    def test_missing_candidate_raises(self):
        with self.assertRaises(ValueError):
            argmax_within({"phase_0": 1.0}, ["phase_1"])

    def test_empty_candidates_raise(self):
        with self.assertRaises(ValueError):
            argmax_within({"phase_0": 1.0}, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
