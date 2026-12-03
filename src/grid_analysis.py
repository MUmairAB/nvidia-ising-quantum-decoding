"""Evaluate stored per-shot predictions of the experiment grid against the recorded observables."""

import json
from pathlib import Path

import numpy as np

from src.decoder_statistics import (
    bootstrap_error_count_ratio,
    count_discordant_pairs,
    exact_mcnemar_p_value,
    holm_adjust,
    percentile_interval,
    wilson_interval,
)
from src.decoding_pipeline import CORRELATED_ALONE_NAME, CORRELATED_SECOND_STAGE_NAME
from src.experiment_grid import GRID_DIRECTORY

SIGNIFICANCE_LEVEL = 0.05
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261202
# Index of each tested arm in the seed of its bootstrap stream.
BOOTSTRAP_ARM_INDEX = {"ising_fast": 0, "ising_accurate": 1}
PREDICTION_FILE_NAMES = {
    "pymatching_only": "pymatching_predictions",
    "ising_fast": "ising_decoding_pymatching_predictions",
    "ising_accurate": "ising_decoding_pymatching_predictions",
}


def load_run_record(setting_name, arm, grid_directory=GRID_DIRECTORY):
    """Return the record that a decoding job wrote for one setting and arm."""
    with open(Path(grid_directory) / setting_name / arm / "run_record.json", encoding="utf-8") as handle:
        return json.load(handle)


def load_arm_predictions(setting_name, arm, basis, grid_directory=GRID_DIRECTORY):
    """Return the stored predictions of one repository arm for one setting and basis."""
    directory = Path(grid_directory) / setting_name / arm / f"decode_{basis}"
    predictions = np.load(directory / f"{basis}_{PREDICTION_FILE_NAMES[arm]}.npy")
    return predictions.reshape(-1).astype(np.uint8)


def load_own_pymatching_predictions(setting_name, arm, basis, grid_directory=GRID_DIRECTORY):
    """Return the PyMatching-only predictions that the process of one arm wrote for its detectors."""
    directory = Path(grid_directory) / setting_name / arm / f"decode_{basis}"
    predictions = np.load(directory / f"{basis}_pymatching_predictions.npy")
    return predictions.reshape(-1).astype(np.uint8)


def load_correlated_second_stage_predictions(setting_name, arm, basis, grid_directory=GRID_DIRECTORY):
    """Return the stored predictions of one pre-decoder arm with correlated PyMatching as second stage."""
    directory = Path(grid_directory) / setting_name / arm / f"decode_{basis}"
    predictions = np.load(directory / f"{basis}_{CORRELATED_SECOND_STAGE_NAME}.npy")
    return predictions.reshape(-1).astype(np.uint8)


def load_correlated_alone_predictions(setting_name, arm, basis, grid_directory=GRID_DIRECTORY):
    """Return the predictions of correlated PyMatching alone that the process of one pre-decoder arm stored."""
    directory = Path(grid_directory) / setting_name / arm / f"decode_{basis}"
    predictions = np.load(directory / f"{basis}_{CORRELATED_ALONE_NAME}.npy")
    return predictions.reshape(-1).astype(np.uint8)


def summarize_arm(predictions, observables):
    """Return the error count, shot count, logical error rate and Wilson 95% interval of one arm."""
    observables = observables.reshape(-1)
    error_count = int((predictions.reshape(-1) != observables).sum())
    shot_count = int(observables.size)
    lower, upper = wilson_interval(error_count, shot_count)
    return {
        "errors": error_count,
        "shots": shot_count,
        "logical_error_rate": error_count / shot_count,
        "wilson_95_interval": [lower, upper],
    }


def compare_paired_arms(reference_predictions, tested_predictions, observables):
    """Return the discordant shot counts and the exact McNemar p-value of a tested arm against a reference arm."""
    only_reference_wrong, only_tested_wrong = count_discordant_pairs(
        reference_predictions, tested_predictions, observables
    )
    return {
        "only_reference_wrong": only_reference_wrong,
        "only_tested_wrong": only_tested_wrong,
        "exact_mcnemar_p_value": exact_mcnemar_p_value(only_reference_wrong, only_tested_wrong),
    }


def classify_holm_family(comparisons, significance_level=SIGNIFICANCE_LEVEL):
    """Add the Holm-adjusted p-value and the verdict of each comparison in one family, in place."""
    # A missing comparison enters the correction with p = 1.
    p_values = [
        1.0 if comparison is None else comparison["exact_mcnemar_p_value"] for comparison in comparisons
    ]
    adjusted_values = holm_adjust(p_values)
    for comparison, adjusted in zip(comparisons, adjusted_values):
        if comparison is None:
            continue
        comparison["holm_adjusted_p_value"] = adjusted
        if adjusted >= significance_level:
            comparison["verdict"] = "no difference"
        elif comparison["only_tested_wrong"] < comparison["only_reference_wrong"]:
            comparison["verdict"] = "improvement"
        else:
            comparison["verdict"] = "deterioration"
    return adjusted_values


def apply_distance_rule(verdicts):
    """Return the verdict of the first hypothesis for the conditions of one distance."""
    improved = sum(verdict == "improvement" for verdict in verdicts)
    deteriorated = sum(verdict == "deterioration" for verdict in verdicts)
    if improved == 0:
        return "not supported"
    if deteriorated == 0:
        return "supported"
    return "mixed"


def improvement_ratio_replicates(paired_outcome_counts, setting_index, tested_arm):
    """Return the bootstrap replicates of the improvement ratio of one setting and tested arm."""
    seed = [BOOTSTRAP_SEED, int(setting_index), BOOTSTRAP_ARM_INDEX[tested_arm]]
    return bootstrap_error_count_ratio(paired_outcome_counts, BOOTSTRAP_RESAMPLES, seed)


def summarize_ratio(replicates, confidence_level):
    """Return the percentile interval of ratio replicates and whether it lies entirely below one."""
    lower, upper = percentile_interval(replicates, confidence_level)
    return {
        "confidence_level": confidence_level,
        "interval": [lower, upper],
        "entirely_below_one": bool(upper < 1.0),
    }


def validate_run(
    setting_name,
    arm,
    manifest,
    shots_per_basis,
    grid_directory=GRID_DIRECTORY,
    reference_directory=None,
    needs_correlated_second_stage=False,
):
    """Return whether the stored run of one setting and arm is present and valid, with the reasons if not."""
    bases = ("X", "Z")
    if reference_directory is None:
        reference_directory = grid_directory
    manifest_files = {entry["name"]: entry["files"] for entry in manifest["settings"]}[setting_name]
    entry = {"present": False, "valid": False, "reasons": []}
    try:
        record = load_run_record(setting_name, arm, grid_directory)
        entry["present"] = True
        for basis in bases:
            if record["sample_sha256"][basis] != manifest_files[basis]["zeroed_copy_sha256"]:
                entry["reasons"].append(f"{basis}: decoded file differs from the manifest")
            predictions = load_arm_predictions(setting_name, arm, basis, grid_directory)
            if len(predictions) != shots_per_basis:
                entry["reasons"].append(f"{basis}: {len(predictions)} predictions")
            if arm != "pymatching_only":
                # The process of a pre-decoder arm must have read the detectors of the PyMatching-only run.
                own = load_own_pymatching_predictions(setting_name, arm, basis, grid_directory)
                reference = load_arm_predictions(setting_name, "pymatching_only", basis, reference_directory)
                differing = int((own != reference).sum())
                if differing:
                    entry["reasons"].append(f"{basis}: {differing} own PyMatching-only predictions differ")
        if arm != "pymatching_only":
            if record["checkpoint_sha256"] != manifest["checkpoints"][arm]["full_precision_sha256"]:
                entry["reasons"].append("checkpoint differs from the manifest")
            if needs_correlated_second_stage:
                if not record.get("correlated_second_stage"):
                    entry["reasons"].append("the run has no correlated second stage")
                else:
                    differing = sum(record["rebuilt_matcher_differences"].values())
                    if differing:
                        entry["reasons"].append(f"{differing} predictions of the rebuilt matcher differ")
                    for basis in bases:
                        stored = load_correlated_second_stage_predictions(setting_name, arm, basis, grid_directory)
                        if len(stored) != shots_per_basis:
                            entry["reasons"].append(f"{basis}: {len(stored)} predictions of the correlated second stage")
        entry["wall_seconds"] = sum(record["timing"][basis]["wall_seconds"] for basis in bases)
        entry["cpu_seconds"] = sum(record["timing"][basis]["cpu_seconds"] for basis in bases)
        entry["node"] = record["machine"]["node"]
        entry["valid"] = not entry["reasons"]
    except FileNotFoundError as error:
        entry["reasons"].append(f"missing: {Path(error.filename).name}")
    return entry
