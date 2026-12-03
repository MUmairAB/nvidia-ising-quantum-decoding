"""Tests for the evaluation of the experiment grid."""

import numpy as np

from src.experiment_grid import list_grid_settings
from src.grid_analysis import (
    apply_distance_rule,
    classify_holm_family,
    compare_paired_arms,
    improvement_ratio_replicates,
    summarize_arm,
    summarize_ratio,
)


def test_grid_has_fourteen_distinct_settings_and_twelve_primary_conditions():
    """Check the number of settings and of primary conditions that the protocol names."""
    settings = list_grid_settings()
    names = [setting["name"] for setting in settings]
    assert len(names) == 14 and len(set(names)) == 14
    primary = [setting for setting in settings if setting["role"] == "native layout and noise"]
    assert 2 * len(primary) == 12
    noise_change = [setting for setting in settings if setting["role"] == "noise change"]
    for setting in noise_change:
        parameters = setting["run_settings"]["noise_model_parameters"]
        assert parameters["p_prep_X"] == 0.01 and parameters["p_meas_Z"] == 0.01
        assert parameters["p_idle_cnot_X"] == 0.001


def test_summarize_arm_counts_errors():
    """Check the error count and rate of a small example."""
    summary = summarize_arm(np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1]))
    assert summary["errors"] == 2 and summary["shots"] == 4
    assert summary["logical_error_rate"] == 0.5


def test_holm_family_gives_direction_and_treats_missing_as_one():
    """Check verdicts in both directions and that a missing comparison enters with p = 1."""
    observables = np.zeros(4000, dtype=np.uint8)
    reference = np.zeros(4000, dtype=np.uint8)
    reference[:60] = 1
    better = np.zeros(4000, dtype=np.uint8)
    worse = np.zeros(4000, dtype=np.uint8)
    worse[:60] = 1
    worse[100:160] = 1
    comparisons = [
        compare_paired_arms(reference, better, observables),
        compare_paired_arms(reference, worse, observables),
        compare_paired_arms(reference, reference, observables),
        None,
    ]
    adjusted = classify_holm_family(comparisons)
    assert [comparison["verdict"] for comparison in comparisons[:3]] == [
        "improvement",
        "deterioration",
        "no difference",
    ]
    assert adjusted[3] == 1.0


def test_distance_rule_follows_the_three_cases():
    """Check supported, not supported and mixed."""
    assert apply_distance_rule(["improvement", "no difference", "no difference", "no difference"]) == "supported"
    assert apply_distance_rule(["no difference"] * 4) == "not supported"
    assert apply_distance_rule(["deterioration", "no difference", "no difference", "no difference"]) == "not supported"
    assert apply_distance_rule(["improvement", "deterioration", "no difference", "no difference"]) == "mixed"


def test_ratio_replicates_repeat_and_differ_between_settings():
    """Check that the bootstrap stream depends on the setting and arm and repeats for the same key."""
    counts = [(260000, 900, 600, 644), (260100, 800, 650, 594)]
    first = improvement_ratio_replicates(counts, 4, "ising_fast")
    assert np.array_equal(first, improvement_ratio_replicates(counts, 4, "ising_fast"))
    assert not np.array_equal(first, improvement_ratio_replicates(counts, 5, "ising_fast"))
    summary = summarize_ratio(first, 0.95)
    assert summary["interval"][0] > 1.0 and not summary["entirely_below_one"]
