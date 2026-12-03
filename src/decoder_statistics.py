"""Interval estimates and tests for logical error counts of paired decoders."""

import math

import numpy as np
from scipy import stats


def wilson_interval(error_count, shot_count, confidence_level=0.95):
    """Return the Wilson score interval of a binomial proportion."""
    if shot_count <= 0:
        raise ValueError("shot_count must be positive")
    quantile = stats.norm.ppf(0.5 + confidence_level / 2.0)
    proportion = error_count / shot_count
    denominator = 1.0 + quantile**2 / shot_count
    center = (proportion + quantile**2 / (2.0 * shot_count)) / denominator
    half_width = (
        quantile
        * math.sqrt(
            proportion * (1.0 - proportion) / shot_count + quantile**2 / (4.0 * shot_count**2)
        )
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def two_sample_proportion_test(first_errors, first_shots, second_errors, second_shots):
    """Return the two-sided p-value of the pooled two-proportion z-test."""
    pooled = (first_errors + second_errors) / (first_shots + second_shots)
    standard_error = math.sqrt(pooled * (1.0 - pooled) * (1.0 / first_shots + 1.0 / second_shots))
    if standard_error == 0.0:
        return 1.0
    statistic = (first_errors / first_shots - second_errors / second_shots) / standard_error
    return float(2.0 * stats.norm.sf(abs(statistic)))


def count_discordant_pairs(first_predictions, second_predictions, observables):
    """Return the shots where only the first decoder fails and where only the second fails."""
    first_wrong = first_predictions.reshape(-1) != observables.reshape(-1)
    second_wrong = second_predictions.reshape(-1) != observables.reshape(-1)
    only_first_wrong = int((first_wrong & ~second_wrong).sum())
    only_second_wrong = int((~first_wrong & second_wrong).sum())
    return only_first_wrong, only_second_wrong


def exact_mcnemar_p_value(only_first_wrong, only_second_wrong):
    """Return the two-sided exact McNemar p-value from the two discordant counts."""
    discordant = only_first_wrong + only_second_wrong
    if discordant == 0:
        return 1.0
    tail = stats.binom.cdf(min(only_first_wrong, only_second_wrong), discordant, 0.5)
    return float(min(1.0, 2.0 * tail))


def holm_adjust(p_values):
    """Return the Holm-adjusted p-values in the order of the input."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running_maximum = 0.0
    for rank, index in enumerate(order):
        running_maximum = max(running_maximum, (count - rank) * p_values[index])
        adjusted[index] = min(1.0, running_maximum)
    return adjusted


def count_paired_outcomes(first_predictions, second_predictions, observables):
    """Return the shot counts where neither, only the first, only the second, or both decoders fail."""
    first_wrong = first_predictions.reshape(-1) != observables.reshape(-1)
    second_wrong = second_predictions.reshape(-1) != observables.reshape(-1)
    return (
        int((~first_wrong & ~second_wrong).sum()),
        int((first_wrong & ~second_wrong).sum()),
        int((~first_wrong & second_wrong).sum()),
        int((first_wrong & second_wrong).sum()),
    )


def bootstrap_error_counts(paired_outcome_counts, resample_count, seed):
    """Return bootstrap replicates of the error counts of both arms, summed over sample files, and the shots."""
    generator = np.random.default_rng(seed)
    first_errors = np.zeros(resample_count)
    second_errors = np.zeros(resample_count)
    total_shots = 0
    for counts in paired_outcome_counts:
        shot_count = int(sum(counts))
        total_shots += shot_count
        # Resampling shots with replacement, both outcomes of a shot together, is a
        # multinomial draw over the four paired outcomes.
        draws = generator.multinomial(shot_count, np.asarray(counts) / shot_count, size=resample_count)
        first_errors += draws[:, 1] + draws[:, 3]
        second_errors += draws[:, 2] + draws[:, 3]
    return first_errors, second_errors, total_shots


def bootstrap_error_count_ratio(paired_outcome_counts, resample_count, seed):
    """Return bootstrap replicates of first-arm errors over second-arm errors, summed over sample files."""
    first_errors, second_errors, _ = bootstrap_error_counts(paired_outcome_counts, resample_count, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        return first_errors / second_errors


def percentile_interval(replicates, confidence_level=0.95):
    """Return the percentile interval of bootstrap replicates."""
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(np.asarray(replicates), [tail, 1.0 - tail], method="inverted_cdf")
    return float(lower), float(upper)
