"""Tests for the settings, the sample-file copies and the input boundary of the runner."""

import json

import numpy as np
import pytest
import stim

from src.decoding_pipeline import (
    REPOSITORY_DIRECTORY,
    build_child_environment,
    build_noise_model_parameters,
    build_run_settings,
    build_workflow_command,
    count_logical_errors,
    read_sample_file,
    write_blinded_sample_directory,
    write_shuffled_observable_directory,
)

DETECTOR_COUNT = 6
SHOT_COUNT = 200


@pytest.fixture
def sample_directory(tmp_path):
    """Write a small pair of sample files with random detectors and observables."""
    generator = np.random.default_rng(7)
    directory = tmp_path / "stim_samples"
    directory.mkdir()
    for basis in ("X", "Z"):
        shots = generator.integers(0, 2, size=(SHOT_COUNT, DETECTOR_COUNT + 1)).astype(np.bool_)
        stim.write_shot_data_file(
            data=shots,
            path=str(directory / f"samples_{basis}.dets"),
            format="dets",
            num_detectors=DETECTOR_COUNT,
            num_observables=1,
        )
        metadata = {"num_detectors": DETECTOR_COUNT, "num_observables": 1, "basis": basis}
        (directory / f"metadata_{basis}.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


def test_noise_parameters_match_the_public_default_at_the_default_rate():
    """Compare our mapping at 0.003 with the 25 values of the repository's public config."""
    yaml = pytest.importorskip("yaml")
    config_path = REPOSITORY_DIRECTORY / "conf" / "config_public.yaml"
    if not config_path.exists():
        pytest.skip("the repository clone is not present")
    public_noise_model = yaml.safe_load(config_path.read_text())["data"]["noise_model"]
    assert build_noise_model_parameters(0.003) == pytest.approx(public_noise_model)
    assert len(public_noise_model) == 25


def test_preparation_and_measurement_factor_changes_only_those_four_parameters():
    """Check that the noise change of the second question touches four parameters only."""
    unchanged = build_noise_model_parameters(0.003)
    changed = build_noise_model_parameters(0.003, preparation_and_measurement_factor=5.0)
    different = {name for name in unchanged if unchanged[name] != changed[name]}
    assert different == {"p_prep_X", "p_prep_Z", "p_meas_X", "p_meas_Z"}
    assert changed["p_prep_X"] == pytest.approx(5.0 * unchanged["p_prep_X"])


def test_blinded_copy_keeps_detectors_and_removes_observables(sample_directory, tmp_path):
    """Check that the decoder-side copy holds the same detectors and no observable flip."""
    blinded_directory = write_blinded_sample_directory(sample_directory, tmp_path / "blinded")
    for basis in ("X", "Z"):
        detectors, observables = read_sample_file(sample_directory, basis)
        blinded_detectors, blinded_observables = read_sample_file(blinded_directory, basis)
        assert np.array_equal(detectors, blinded_detectors)
        assert observables.sum() > 0
        assert blinded_observables.sum() == 0
        assert " L0" not in (blinded_directory / f"samples_{basis}.dets").read_text()


def test_shuffled_copy_keeps_detectors_and_permutes_observables(sample_directory, tmp_path):
    """Check that the shuffled copy holds the same detectors and a permutation of observables."""
    shuffled_directory = write_shuffled_observable_directory(
        sample_directory, tmp_path / "shuffled", seed=11
    )
    for basis in ("X", "Z"):
        detectors, observables = read_sample_file(sample_directory, basis)
        shuffled_detectors, shuffled_observables = read_sample_file(shuffled_directory, basis)
        assert np.array_equal(detectors, shuffled_detectors)
        assert shuffled_observables.sum() == observables.sum()
        assert not np.array_equal(observables, shuffled_observables)


def test_child_environment_carries_no_inherited_variable(monkeypatch, tmp_path):
    """Check that a decoder process receives only the variables that the runner names."""
    monkeypatch.setenv("HF_TOKEN", "placeholder")
    monkeypatch.setenv("UNRELATED_SETTING", "placeholder")
    environment = build_child_environment(100, tmp_path, {"PREDECODER_DECODE_MODE": "pymatching_only"})
    assert "HF_TOKEN" not in environment
    assert "UNRELATED_SETTING" not in environment
    assert environment["PREDECODER_INFERENCE_NUM_SAMPLES"] == "100"


def test_child_environment_names_only_the_run_directory_for_outputs(tmp_path):
    """Check that the output folder given to a decoder process is the folder of its own run."""
    run_directory = tmp_path / "outputs" / "one_run"
    environment = build_child_environment(100, run_directory)
    assert environment["PREDECODER_BASE_OUTPUT_DIR"] == str(run_directory)
    named_folders = [value for name, value in environment.items() if name.startswith("PREDECODER_")]
    assert str(run_directory.parent) not in named_folders


def test_workflow_command_carries_the_condition():
    """Check that the command passes distance, rounds, orientation and all 25 noise values."""
    settings = build_run_settings(5, 0.006, orientation="O3")
    command = build_workflow_command("inference", settings, "outputs/example_run")
    assert "distance=5" in command
    assert "n_rounds=5" in command
    assert "data.code_rotation=O3" in command
    assert sum(argument.startswith("data.noise_model.") for argument in command) == 25


def test_count_logical_errors():
    """Count the shots whose prediction differs from the observable."""
    assert count_logical_errors(np.array([0, 1, 1, 0]), np.array([[0], [0], [1], [1]])) == 2
