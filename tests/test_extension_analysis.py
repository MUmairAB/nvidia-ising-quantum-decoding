"""Tests for the evaluation of the extension comparisons."""

import numpy as np

from src.extension_analysis import (
    apply_rule_by_group,
    evaluate_family,
    summarize_improvement_ratio,
    summarize_ratio_of_ratios,
)


def build_condition(shot_count, first_wrong, second_wrong, group):
    """Return one condition in which the two arms are wrong on the given numbers of distinct shots."""
    observables = np.zeros(shot_count, dtype=np.uint8)
    first = np.zeros(shot_count, dtype=np.uint8)
    second = np.zeros(shot_count, dtype=np.uint8)
    first[:first_wrong] = 1
    second[first_wrong : first_wrong + second_wrong] = 1
    return {
        "group": group,
        "observables": observables,
        "predictions": {"ising_fast": first, "pymatching_only": second},
    }


def test_family_reports_direction_and_missing_conditions():
    """Check the verdict of each direction and that a missing arm gives no comparison."""
    conditions = [
        build_condition(5000, 20, 200, "a"),
        build_condition(5000, 200, 20, "a"),
        build_condition(5000, 50, 50, "b"),
        {"group": "b", "observables": np.zeros(10, dtype=np.uint8), "predictions": {}},
    ]
    comparisons = evaluate_family(conditions, "ising_fast", "pymatching_only")
    assert [None if entry is None else entry["verdict"] for entry in comparisons] == [
        "improvement",
        "deterioration",
        "no difference",
        None,
    ]
    assert comparisons[0]["paired_outcomes"] == [4780, 200, 20, 0]
    assert comparisons[0]["paired_outcomes_by_file"] == [[4780, 200, 20, 0]]
    assert comparisons[0]["second_arm_errors"] == 200 and not comparisons[0]["low_powered"]
    assert comparisons[2]["second_arm_errors"] == 50 and comparisons[2]["low_powered"]
    conditions[0]["file_slices"] = [slice(0, 100), slice(100, 5000)]
    pooled = evaluate_family(conditions[:1], "ising_fast", "pymatching_only")[0]
    assert pooled["paired_outcomes_by_file"] == [[0, 80, 20, 0], [4780, 120, 0, 0]]
    verdicts = apply_rule_by_group(conditions, comparisons, lambda condition: condition["group"])
    assert verdicts["a"]["verdict"] == "mixed" and verdicts["b"]["verdict"] == "not supported"


def test_improvement_ratio_is_second_arm_errors_over_first_arm_errors():
    """Check the direction of the ratio and that the interval surrounds it."""
    paired_outcomes = [[4780, 200, 20, 0], [4700, 180, 20, 100]]
    summary, replicates = summarize_improvement_ratio(paired_outcomes, 0, "ising_fast", "pymatching_only")
    assert summary["second_arm_errors"] == 480 and summary["first_arm_errors"] == 140
    assert summary["interval_95"][0] < summary["improvement_ratio"] < summary["interval_95"][1]
    assert summary["interval_excludes_one"] and len(replicates) == 10000
    again, _ = summarize_improvement_ratio(paired_outcomes, 0, "ising_fast", "pymatching_only")
    assert again == summary


def test_ratio_of_ratios_reports_its_position_against_one():
    """Check the three positions of the interval."""
    ones = np.ones(1000)
    assert summarize_ratio_of_ratios(2 * ones, ones, 0.95)["position"] == "above one"
    assert summarize_ratio_of_ratios(ones, 2 * ones, 0.95)["position"] == "below one"
    spread = np.linspace(0.5, 1.5, 1000)
    assert summarize_ratio_of_ratios(spread, ones, 0.95)["position"] == "contains one"


def test_per_round_rate_inverts_the_accumulation_over_rounds():
    """A per-round rate that is accumulated over the rounds gives the per-shot rate back."""
    from src.extension_analysis import per_round_rate

    rate_per_round = 0.001
    rate_per_shot = (1.0 - (1.0 - 2.0 * rate_per_round) ** 104) / 2.0
    assert abs(float(per_round_rate(rate_per_shot, 104)) - rate_per_round) < 1e-12


def test_per_round_ratio_is_close_to_the_per_shot_ratio_at_small_rates():
    """At small error rates the per-round ratio equals the per-shot ratio to first order."""
    from src.extension_analysis import summarize_per_round_ratio

    # Order of the four counts: neither wrong, only the second arm wrong, only the first arm wrong, both wrong.
    summary, replicates = summarize_per_round_ratio([[99700, 150, 50, 100]], 0, "ising_fast", "pymatching_only", 13)
    assert abs(summary["per_round_ratio"] - 250 / 150) < 0.01
    assert len(replicates) == 10000
    assert summary["interval_95"][0] < summary["per_round_ratio"] < summary["interval_95"][1]


def test_residual_summary_gives_reduction_factor_and_time_per_round():
    """The residual summary divides events and seconds by shots and rounds."""
    from src.extension_analysis import summarize_residual_and_matching

    record = {
        "syndrome_rounds": 10,
        "residual_statistics": {
            "X": {
                "shots": 1000,
                "detectors_per_shot": 240,
                "original_detection_events": 8000,
                "residual_detection_events": 2000,
                "shots_without_residual_events": 400,
            }
        },
        "matching_seconds": {
            "X": {
                "original_uncorrelated": 0.04,
                "original_correlated": 0.08,
                "residual_uncorrelated": 0.01,
                "residual_correlated": 0.02,
            }
        },
    }
    summary = summarize_residual_and_matching(record)["X"]
    assert summary["reduction_factor"] == 4.0
    assert summary["share_of_shots_without_residual_events"] == 0.4
    assert abs(summary["matching_microseconds_per_shot_and_round"]["original_uncorrelated"] - 4.0) < 1e-9
    assert abs(summary["uncorrelated_time_ratio"] - 4.0) < 1e-9


def test_inference_with_a_batch_size_starts_through_the_launcher():
    """Only an inference command with a batch size replaces the repository's entry point by the launcher."""
    from src.decoding_pipeline import build_run_settings, build_workflow_command

    default_settings = build_run_settings(13, 0.003, syndrome_rounds=104)
    batch_settings = build_run_settings(13, 0.003, syndrome_rounds=104, inference_batch_size=256)
    default_command = build_workflow_command("inference", default_settings, "run")
    batch_command = build_workflow_command("inference", batch_settings, "run")
    assert default_command[2] == "code/workflows/run.py"
    assert batch_command[2].endswith("src/repository_entry.py") and batch_command[3] == "256"
    assert batch_command[4:] == default_command[3:]
    assert "n_rounds=104" in batch_command
    assert build_workflow_command("generate_stim_data", batch_settings, "run")[2] == "code/workflows/run.py"


def test_second_extension_lists_its_settings_and_its_control():
    """The second extension has 28 sample file pairs in 22 settings and one batch-size control."""
    from src.experiment_grid import find_setting, list_second_extension_controls, list_second_extension_settings

    settings = list_second_extension_settings()
    assert len(settings) == 28
    assert len({setting["condition_setting"] for setting in settings}) == 22
    assert sum(setting["role"] == "many rounds" for setting in settings) == 5
    control = list_second_extension_controls()[0]
    assert find_setting(control["name"], second_extension=True)["run_settings"]["inference_batch_size"] == 256
    assert all(setting["run_settings"]["inference_batch_size"] is None for setting in settings if setting["role"] == "error-rate sweep")


def test_third_extension_lists_the_rounds_sweep():
    """The rounds sweep has 14 sample file pairs with equal total rounds inside each cell and batches of 256."""
    from src.experiment_grid import find_setting, list_third_extension_settings

    settings = list_third_extension_settings()
    assert len(settings) == 14
    assert len({setting["name"] for setting in settings}) == 14
    assert "d13_p0.006_O1_factor1_rounds104" not in {setting["name"] for setting in settings}
    cells = {}
    for setting in settings:
        run_settings = setting["run_settings"]
        assert run_settings["inference_batch_size"] == 256
        assert run_settings["syndrome_rounds"] % run_settings["code_distance"] == 0
        cell = (run_settings["code_distance"], run_settings["physical_error_rate"])
        cells.setdefault(cell, set()).add(setting["shots_per_basis"] * run_settings["syndrome_rounds"])
    assert all(len(totals) == 1 for totals in cells.values())
    assert sorted(cells) == [(5, 0.003), (5, 0.006), (9, 0.003), (9, 0.006), (13, 0.006)]
    found = find_setting("d9_p0.003_O1_factor1_rounds72", third_extension=True)
    assert found["shots_per_basis"] == 65536 and found["run_settings"]["syndrome_rounds"] == 72


def test_rounds_sweep_task_groups_bound_the_cost():
    """The 15 job arrays hold the 42 tasks once each, and the wall limits bound the cost of each tranche."""
    from src.experiment_grid import list_third_extension_settings, list_third_extension_task_groups

    groups = list_third_extension_task_groups()
    assert len(groups) == 15
    tasks = [(task["setting"], group["arm"]) for group in groups for task in group["tasks"]]
    assert len(tasks) == 42 and len(set(tasks)) == 42
    assert {setting for setting, _ in tasks} == {setting["name"] for setting in list_third_extension_settings()}
    worst_case = {1: 0.0, 2: 0.0}
    for group in groups:
        worst_case[group["tranche"]] += group["worst_case_core_hours"]
    assert abs(worst_case[1] - 164.2667) < 0.001 and worst_case[1] <= 165.0
    assert abs(worst_case[2] - 60.8) < 0.001
    assert {group["name"] for group in groups if group["tranche"] == 2} == {
        f"rounds_sweep_d9_p0.003_{arm}" for arm in ("pymatching_only", "ising_fast", "ising_accurate")
    }


def test_basis_rule_has_three_verdicts_in_both_directions():
    """A claim is confirmed or contradicted only when the bases do not disagree and one shows a difference."""
    from src.extension_analysis import apply_basis_rule

    assert apply_basis_rule(["improvement", "no difference"]) == "confirmed"
    assert apply_basis_rule(["deterioration", "no difference"]) == "contradicted"
    assert apply_basis_rule(["no difference", "no difference"]) == "undecided"
    assert apply_basis_rule(["improvement", "deterioration"]) == "undecided"
    assert apply_basis_rule(["deterioration", "deterioration"], lower_error_rate_claimed=False) == "confirmed"
    assert apply_basis_rule(["improvement", "no difference"], lower_error_rate_claimed=False) == "contradicted"


def test_stream_suffix_gives_another_bootstrap_stream():
    """The X-basis ratio uses a stream that differs from the stream of the pooled ratio."""
    from src.extension_analysis import ratio_replicates

    counts = [[99700, 150, 50, 100]]
    pooled = ratio_replicates(counts, 0, "ising_fast", "pymatching_only", 20261204)
    x_only = ratio_replicates(counts, 0, "ising_fast", "pymatching_only", 20261204, (1,))
    again = ratio_replicates(counts, 0, "ising_fast", "pymatching_only", 20261204)
    assert (pooled == again).all() and not (pooled == x_only).all()


def test_pooled_run_records_sum_counts_and_times():
    """Pooling the records of two files sums events and seconds and keeps the detectors per shot."""
    from src.extension_analysis import pool_run_records, summarize_residual_and_matching

    record = {
        "syndrome_rounds": 10,
        "residual_statistics": {"X": {"shots": 1000, "detectors_per_shot": 240, "original_detection_events": 8000, "residual_detection_events": 2000, "shots_without_residual_events": 400}},
        "matching_seconds": {"X": {"original_uncorrelated": 0.04, "original_correlated": 0.08, "residual_uncorrelated": 0.01, "residual_correlated": 0.02}},
        "timing": {"X": {"cpu_seconds": 5.0, "wall_seconds": 1.0}},
    }
    pooled = pool_run_records([record, record])
    assert pooled["residual_statistics"]["X"]["shots"] == 2000
    assert pooled["residual_statistics"]["X"]["detectors_per_shot"] == 240
    summary = summarize_residual_and_matching(pooled)["X"]
    assert summary["reduction_factor"] == 4.0
    assert abs(summary["process_microseconds_per_shot_and_round"] - 500.0) < 1e-9
