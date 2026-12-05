"""Tests of the fit of the logical fidelity decay over syndrome rounds."""

import numpy as np

from src.rounds_analysis import (
    compute_fit_weights,
    compute_log_fidelity,
    fit_fidelity_decay,
    predict_error_rate,
)

ROUNDS = np.array([5.0, 10.0, 20.0, 40.0])
SHOTS = np.array([400000.0, 200000.0, 100000.0, 50000.0])


def build_exact_counts(bulk_rate, offset_probability):
    """Return error counts that follow a decay with the given rate per round and offset exactly."""
    fidelity = (1.0 - 2.0 * offset_probability) * (1.0 - 2.0 * bulk_rate) ** ROUNDS
    return SHOTS * (1.0 - fidelity) / 2.0


def test_fit_recovers_the_rate_and_the_offset_of_an_exact_decay():
    """Counts that follow the model exactly give back its rate per round and its intercept."""
    counts = build_exact_counts(0.004, 0.01)
    fit = fit_fidelity_decay(ROUNDS, counts, SHOTS, compute_fit_weights(counts, SHOTS))
    assert abs(fit["bulk_rate_per_round"] - 0.004) < 1e-12
    assert abs(fit["intercept"] - np.log(1.0 - 0.02)) < 1e-12
    assert fit["weighted_residual_sum_of_squares"] < 1e-12
    assert np.allclose(predict_error_rate(fit, ROUNDS), counts / SHOTS)


def test_fit_handles_replicates_on_leading_axes():
    """A stack of count sets gives one fit per set, equal to the fit of each set alone."""
    first = build_exact_counts(0.004, 0.01)
    second = build_exact_counts(0.002, -0.005)
    weights = compute_fit_weights(first, SHOTS)
    stacked = fit_fidelity_decay(ROUNDS, np.stack([first, second]), SHOTS, weights)
    alone = fit_fidelity_decay(ROUNDS, second, SHOTS, weights)
    assert stacked["slope"].shape == (2,)
    assert abs(stacked["bulk_rate_per_round"][1] - alone["bulk_rate_per_round"]) < 1e-15
    assert abs(stacked["bulk_rate_per_round"][1] - 0.002) < 1e-12


def test_offset_in_rounds_has_the_sign_of_the_extra_errors():
    """A positive offset probability gives a positive offset in rounds, a negative one a negative offset."""
    for offset_probability in (0.01, -0.01):
        counts = build_exact_counts(0.004, offset_probability)
        fit = fit_fidelity_decay(ROUNDS, counts, SHOTS, compute_fit_weights(counts, SHOTS))
        assert np.sign(fit["offset_rounds"]) == np.sign(offset_probability)


def test_weights_follow_the_binomial_variance():
    """The weight of a point is the inverse delta-method variance of its log fidelity."""
    counts = np.array([1000.0])
    shots = np.array([100000.0])
    rate = 0.01
    expected = shots * (1.0 - 2.0 * rate) ** 2 / (4.0 * rate * (1.0 - rate))
    assert np.allclose(compute_fit_weights(counts, shots), expected)
    assert np.allclose(compute_log_fidelity(counts, shots), np.log(0.98))
