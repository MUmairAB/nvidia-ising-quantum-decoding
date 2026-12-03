"""Tests for the interval estimates and paired tests."""

import numpy as np
import pytest
from scipy import stats

from src.decoder_statistics import (
    bootstrap_error_count_ratio,
    count_discordant_pairs,
    count_paired_outcomes,
    exact_mcnemar_p_value,
    holm_adjust,
    percentile_interval,
    two_sample_proportion_test,
    wilson_interval,
)


def test_wilson_interval_matches_scipy():
    """Compare the Wilson interval with the SciPy implementation."""
    lower, upper = wilson_interval(1404, 524288)
    reference = stats.binomtest(1404, 524288).proportion_ci(confidence_level=0.95, method="wilson")
    assert lower == pytest.approx(reference.low, rel=1e-9)
    assert upper == pytest.approx(reference.high, rel=1e-9)


def test_wilson_interval_with_zero_errors_has_zero_lower_bound():
    """Check that zero errors give a lower bound of zero and a positive upper bound."""
    lower, upper = wilson_interval(0, 10000)
    assert lower == 0.0
    assert 0.0 < upper < 0.001


def test_two_sample_test_is_one_for_equal_rates_and_small_for_distant_rates():
    """Check the two-sample test at its two extremes."""
    assert two_sample_proportion_test(100, 10000, 100, 10000) == pytest.approx(1.0)
    assert two_sample_proportion_test(100, 10000, 300, 10000) < 1e-6


def test_exact_mcnemar_matches_binomial_test():
    """Compare the exact McNemar p-value with the two-sided binomial test."""
    reference = stats.binomtest(12, 12 + 30, 0.5).pvalue
    assert exact_mcnemar_p_value(12, 30) == pytest.approx(reference, rel=1e-9)
    assert exact_mcnemar_p_value(30, 12) == pytest.approx(reference, rel=1e-9)
    assert exact_mcnemar_p_value(0, 0) == 1.0


def test_count_discordant_pairs():
    """Count the shots on which exactly one of two decoders fails."""
    observables = np.array([0, 0, 1, 1, 0])
    first_predictions = np.array([0, 1, 1, 0, 1])
    second_predictions = np.array([0, 0, 0, 0, 1])
    assert count_discordant_pairs(first_predictions, second_predictions, observables) == (1, 1)


def test_holm_adjust_matches_hand_calculation():
    """Compare the Holm adjustment with a hand calculation, in input order."""
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_paired_outcome_counts_cover_every_shot():
    """Check the four paired outcome counts on a small example."""
    observables = np.array([0, 0, 0, 0, 1, 1])
    first_predictions = np.array([0, 1, 0, 1, 1, 0])
    second_predictions = np.array([0, 0, 1, 1, 1, 1])
    assert count_paired_outcomes(first_predictions, second_predictions, observables) == (2, 2, 1, 1)


def test_bootstrap_ratio_is_one_for_identical_arms():
    """Check that two arms that fail on the same shots give a ratio of one in every replicate."""
    replicates = bootstrap_error_count_ratio([(9000, 0, 0, 1000)], 200, seed=1)
    assert np.all(replicates == 1.0)


def test_bootstrap_ratio_centres_on_the_observed_ratio_and_repeats_with_the_seed():
    """Check the centre of the replicates, the interval and the repeatability of the bootstrap."""
    counts = [(260000, 900, 600, 644), (260100, 800, 650, 594)]
    observed = (900 + 644 + 800 + 594) / (600 + 644 + 650 + 594)
    replicates = bootstrap_error_count_ratio(counts, 4000, seed=20261202)
    lower, upper = percentile_interval(replicates, 0.95)
    assert np.median(replicates) == pytest.approx(observed, rel=0.01)
    assert lower < observed < upper
    assert np.array_equal(replicates, bootstrap_error_count_ratio(counts, 4000, seed=20261202))


def test_percentile_interval_returns_observed_replicates():
    """Check that the interval ends are replicates and that a wider level gives a wider interval."""
    replicates = np.arange(1.0, 1001.0)
    lower, upper = percentile_interval(replicates, 0.95)
    wider_lower, wider_upper = percentile_interval(replicates, 0.983)
    # The lower end is the 25th or 26th value, depending on the rounding of the tail probability.
    assert lower in (25.0, 26.0) and upper == 975.0
    assert wider_lower < lower and wider_upper > upper
