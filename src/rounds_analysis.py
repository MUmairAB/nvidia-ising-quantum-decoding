"""Fit the decay of the logical fidelity over syndrome rounds and separate the rate per round from the offset."""

import numpy as np


def compute_log_fidelity(error_counts, shot_counts):
    """Return ln(1 - 2 k/N), the logarithm of the logical fidelity, for error counts k in N shots."""
    error_rates = np.asarray(error_counts, dtype=float) / np.asarray(shot_counts, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(1.0 - 2.0 * error_rates)


def compute_fit_weights(error_counts, shot_counts):
    """Return the inverse binomial variance of the log fidelity of each point, by the delta method."""
    shot_counts = np.asarray(shot_counts, dtype=float)
    error_rates = np.asarray(error_counts, dtype=float) / shot_counts
    variances = 4.0 * error_rates * (1.0 - error_rates) / (shot_counts * (1.0 - 2.0 * error_rates) ** 2)
    return 1.0 / variances


def fit_fidelity_decay(syndrome_rounds, error_counts, shot_counts, weights):
    """Return the weighted least-squares line of the log fidelity against the rounds, for one or many sets of counts.

    Args:
        syndrome_rounds: the round counts of the points, one per point.
        error_counts: error counts with the points on the last axis; leading axes hold bootstrap replicates.
        shot_counts: the shots of each point.
        weights: the weight of each point, fixed for all replicates.

    Returns:
        A dictionary with the slope, the intercept, the rate per round in the bulk, the offset in rounds and the
        weighted sum of squared residuals, each with the shape of the leading axes.
    """
    rounds = np.asarray(syndrome_rounds, dtype=float)
    weights = np.asarray(weights, dtype=float)
    log_fidelity = compute_log_fidelity(error_counts, shot_counts)
    weight_sum = weights.sum()
    mean_rounds = (weights * rounds).sum() / weight_sum
    mean_log_fidelity = (weights * log_fidelity).sum(axis=-1) / weight_sum
    centred_rounds = rounds - mean_rounds
    slope = (weights * centred_rounds * (log_fidelity - mean_log_fidelity[..., None])).sum(axis=-1) / (
        weights * centred_rounds**2
    ).sum()
    intercept = mean_log_fidelity - slope * mean_rounds
    residuals = log_fidelity - (intercept[..., None] + slope[..., None] * rounds)
    with np.errstate(divide="ignore", invalid="ignore"):
        offset_rounds = intercept / slope
    return {
        "slope": slope,
        "intercept": intercept,
        # A shot of T rounds then fails with probability (1 - exp(intercept) (1 - 2 rate)^T) / 2.
        "bulk_rate_per_round": (1.0 - np.exp(slope)) / 2.0,
        "offset_rounds": offset_rounds,
        "weighted_residual_sum_of_squares": (weights * residuals**2).sum(axis=-1),
    }


def predict_error_rate(fit, syndrome_rounds):
    """Return the error rate per shot that a fitted decay gives at the stated rounds."""
    rounds = np.asarray(syndrome_rounds, dtype=float)
    return (1.0 - np.exp(fit["intercept"] + fit["slope"] * rounds)) / 2.0
