"""Evaluate the paired comparisons of the extension protocol from per-shot predictions."""

import numpy as np

from src.decoder_statistics import (
    bootstrap_error_count_ratio,
    bootstrap_error_counts,
    count_paired_outcomes,
    percentile_interval,
)
from src.grid_analysis import apply_distance_rule, classify_holm_family, compare_paired_arms

EXTENSION_BOOTSTRAP_SEED = 20261203
SECOND_EXTENSION_BOOTSTRAP_SEED = 20261204
BOOTSTRAP_RESAMPLES = 10000
LOW_POWER_ERROR_COUNT = 100
# Index of each comparison (first arm, second arm) in the seed of its bootstrap stream.
COMPARISON_INDEX = {
    ("relabelled_ising_fast", "pymatching_only"): 0,
    ("relabelled_ising_accurate", "pymatching_only"): 1,
    ("relabelled_ising_fast", "ising_fast"): 2,
    ("relabelled_ising_accurate", "ising_accurate"): 3,
    ("ising_fast_correlated", "correlated_pymatching"): 4,
    ("ising_accurate_correlated", "correlated_pymatching"): 5,
    ("ising_fast_correlated", "ising_fast"): 6,
    ("ising_accurate_correlated", "ising_accurate"): 7,
    ("ising_fast", "pymatching_only"): 8,
    ("ising_accurate", "pymatching_only"): 9,
    ("ising_fast", "correlated_pymatching"): 10,
    ("ising_accurate", "correlated_pymatching"): 11,
}


def evaluate_family(conditions, first_arm, second_arm):
    """Return the paired comparison of the first arm against the second for each condition, with Holm verdicts."""
    comparisons = []
    for condition in conditions:
        predictions = condition["predictions"]
        if first_arm not in predictions or second_arm not in predictions:
            comparisons.append(None)
            continue
        comparison = compare_paired_arms(predictions[second_arm], predictions[first_arm], condition["observables"])
        # Order of the four counts: neither wrong, only the second arm wrong, only the first arm wrong, both wrong.
        comparison["paired_outcomes"] = list(
            count_paired_outcomes(predictions[second_arm], predictions[first_arm], condition["observables"])
        )
        # A condition that pools several sample files keeps the counts of each file for the bootstrap.
        file_slices = condition.get("file_slices", [slice(None)])
        comparison["paired_outcomes_by_file"] = [
            list(
                count_paired_outcomes(
                    predictions[second_arm][file_slice],
                    predictions[first_arm][file_slice],
                    condition["observables"][file_slice],
                )
            )
            for file_slice in file_slices
        ]
        comparison["first_arm"] = first_arm
        comparison["second_arm"] = second_arm
        comparison["second_arm_errors"] = comparison["paired_outcomes"][1] + comparison["paired_outcomes"][3]
        comparison["low_powered"] = bool(comparison["second_arm_errors"] < LOW_POWER_ERROR_COUNT)
        comparisons.append(comparison)
    classify_holm_family(comparisons)
    return comparisons


def apply_rule_by_group(conditions, comparisons, group_of):
    """Return the verdict of the distance rule for each group of conditions, with the verdicts it read."""
    groups = {}
    for condition, comparison in zip(conditions, comparisons):
        verdict = "no difference" if comparison is None else comparison["verdict"]
        groups.setdefault(group_of(condition), []).append(verdict)
    return {
        group: {"verdict": apply_distance_rule(verdicts), "conditions": verdicts}
        for group, verdicts in groups.items()
    }


def build_seed_stream(setting_index, first_arm, second_arm, seed_base, stream_suffix=()):
    """Return the seed of the bootstrap stream of one setting and comparison."""
    return [seed_base, int(setting_index), COMPARISON_INDEX[(first_arm, second_arm)], *stream_suffix]


def ratio_replicates(
    paired_outcomes_of_setting,
    setting_index,
    first_arm,
    second_arm,
    seed_base=EXTENSION_BOOTSTRAP_SEED,
    stream_suffix=(),
):
    """Return bootstrap replicates of second-arm errors over first-arm errors, summed over the files of one setting."""
    seed = build_seed_stream(setting_index, first_arm, second_arm, seed_base, stream_suffix)
    return bootstrap_error_count_ratio(paired_outcomes_of_setting, BOOTSTRAP_RESAMPLES, seed)


def apply_basis_rule(verdicts, lower_error_rate_claimed=True):
    """Return confirmed, contradicted or undecided for a claim about the first arm over the bases of one setting."""
    improved = "improvement" in verdicts
    deteriorated = "deterioration" in verdicts
    if not lower_error_rate_claimed:
        # A claim that the first arm has the higher error rate is confirmed by a deterioration.
        improved, deteriorated = deteriorated, improved
    if improved and not deteriorated:
        return "confirmed"
    if deteriorated and not improved:
        return "contradicted"
    return "undecided"


def per_round_rate(error_rate, syndrome_rounds):
    """Return the error rate per round that gives the stated error rate per shot after the stated rounds."""
    error_rate = np.asarray(error_rate, dtype=float)
    with np.errstate(invalid="ignore"):
        return (1.0 - np.power(1.0 - 2.0 * error_rate, 1.0 / syndrome_rounds)) / 2.0


def summarize_per_round_ratio(
    paired_outcomes_of_setting,
    setting_index,
    first_arm,
    second_arm,
    syndrome_rounds,
    seed_base=EXTENSION_BOOTSTRAP_SEED,
    stream_suffix=(),
):
    """Return the ratio of the per-round error rates of the second and the first arm with its 95% interval, and the replicates."""
    second_errors = sum(counts[1] + counts[3] for counts in paired_outcomes_of_setting)
    first_errors = sum(counts[2] + counts[3] for counts in paired_outcomes_of_setting)
    shots = sum(sum(counts) for counts in paired_outcomes_of_setting)
    seed = build_seed_stream(setting_index, first_arm, second_arm, seed_base, stream_suffix)
    # The stream is the one of the per-shot ratio, so both ratios come from the same resamples.
    second_replicates, first_replicates, _ = bootstrap_error_counts(
        paired_outcomes_of_setting, BOOTSTRAP_RESAMPLES, seed
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        replicates = per_round_rate(second_replicates / shots, syndrome_rounds) / per_round_rate(
            first_replicates / shots, syndrome_rounds
        )
        point = float(per_round_rate(second_errors / shots, syndrome_rounds) / per_round_rate(first_errors / shots, syndrome_rounds))
    lower, upper = percentile_interval(replicates, 0.95)
    summary = {
        "syndrome_rounds": int(syndrome_rounds),
        "first_arm_rate_per_round": float(per_round_rate(first_errors / shots, syndrome_rounds)),
        "second_arm_rate_per_round": float(per_round_rate(second_errors / shots, syndrome_rounds)),
        "per_round_ratio": point,
        "interval_95": [lower, upper],
    }
    return summary, replicates


def pool_run_records(run_records):
    """Return one record with the event counts, matching times and process times of several files of a condition summed."""
    pooled = {
        "syndrome_rounds": run_records[0]["syndrome_rounds"],
        "residual_statistics": {},
        "matching_seconds": {},
        "timing": {},
    }
    for basis in run_records[0]["residual_statistics"]:
        counts = [record["residual_statistics"][basis] for record in run_records]
        pooled["residual_statistics"][basis] = {
            key: counts[0][key] if key == "detectors_per_shot" else sum(entry[key] for entry in counts)
            for key in counts[0]
        }
        pooled["matching_seconds"][basis] = {
            key: sum(record["matching_seconds"][basis][key] for record in run_records)
            for key in run_records[0]["matching_seconds"][basis]
        }
        pooled["timing"][basis] = {
            "cpu_seconds": sum(record["timing"][basis]["cpu_seconds"] for record in run_records)
        }
    return pooled


def summarize_residual_and_matching(run_record):
    """Return the detection events before and after the pre-decoder and the matching times of one run, per basis."""
    summary = {}
    for basis, counts in run_record["residual_statistics"].items():
        seconds = run_record["matching_seconds"][basis]
        shots = counts["shots"]
        # Times are given per shot and round.
        rounds = run_record["syndrome_rounds"]
        microseconds = {name: 1e6 * value / (shots * rounds) for name, value in seconds.items()}
        residual_events = counts["residual_detection_events"]
        summary[basis] = {
            "original_events_per_shot": counts["original_detection_events"] / shots,
            "residual_events_per_shot": residual_events / shots,
            "reduction_factor": counts["original_detection_events"] / residual_events if residual_events else float("inf"),
            "share_of_shots_without_residual_events": counts["shots_without_residual_events"] / shots,
            "matching_microseconds_per_shot_and_round": microseconds,
            "uncorrelated_time_ratio": seconds["original_uncorrelated"] / seconds["residual_uncorrelated"],
            "correlated_time_ratio": seconds["original_correlated"] / seconds["residual_correlated"],
        }
        if "timing" in run_record:
            # The whole decoding process of the arm: loading, the network on the CPU and the repository's matching.
            summary[basis]["process_microseconds_per_shot_and_round"] = (
                1e6 * run_record["timing"][basis]["cpu_seconds"] / (shots * rounds)
            )
    return summary


def summarize_improvement_ratio(
    paired_outcomes_of_setting,
    setting_index,
    first_arm,
    second_arm,
    seed_base=EXTENSION_BOOTSTRAP_SEED,
    stream_suffix=(),
):
    """Return the improvement ratio of one setting with its 95% interval, and the replicates."""
    second_errors = sum(counts[1] + counts[3] for counts in paired_outcomes_of_setting)
    first_errors = sum(counts[2] + counts[3] for counts in paired_outcomes_of_setting)
    replicates = ratio_replicates(
        paired_outcomes_of_setting, setting_index, first_arm, second_arm, seed_base, stream_suffix
    )
    lower, upper = percentile_interval(replicates, 0.95)
    summary = {
        "first_arm_errors": int(first_errors),
        "second_arm_errors": int(second_errors),
        "improvement_ratio": second_errors / first_errors if first_errors else float("inf"),
        "interval_95": [lower, upper],
        "interval_excludes_one": bool(lower > 1.0 or upper < 1.0),
    }
    return summary, replicates


def summarize_ratio_of_ratios(numerator_replicates, denominator_replicates, confidence_level):
    """Return the percentile interval of the ratio of two independent sets of replicates and its position against one."""
    quotient = np.asarray(numerator_replicates) / np.asarray(denominator_replicates)
    lower, upper = percentile_interval(quotient, confidence_level)
    if lower > 1.0:
        position = "above one"
    elif upper < 1.0:
        position = "below one"
    else:
        position = "contains one"
    return {"confidence_level": confidence_level, "interval": [lower, upper], "position": position}
