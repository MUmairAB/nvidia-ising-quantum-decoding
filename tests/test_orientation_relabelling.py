"""Tests for the relabelling of detector samples between code orientations."""

import json

import numpy as np
import pytest
import stim

from src.decoding_pipeline import (
    REPOSITORY_DIRECTORY,
    build_repository_circuit,
    build_run_settings,
    decode_residual_with_correlations,
    decode_with_pymatching,
    read_sample_file,
)
from src.experiment_grid import find_setting, list_extension_settings, list_grid_settings
from src.orientation_relabelling import (
    RELABELLING_TARGETS,
    build_error_table,
    build_type_exchange_permutation,
    compare_error_tables,
    locate_detector,
    relabel_detectors,
    write_relabelled_sample_directory,
)

needs_repository = pytest.mark.skipif(
    not (REPOSITORY_DIRECTORY / "code").exists(), reason="the repository clone is not present"
)


def test_detector_layout_covers_every_index_once():
    """Check that the detector positions of both stabilizer types fill the index range without overlap."""
    stabilizers_per_type, syndrome_rounds = 4, 3
    for basis in ("X", "Z"):
        located = [
            locate_detector(stabilizer_type, index, time_block, basis, stabilizers_per_type, syndrome_rounds)
            for stabilizer_type in ("X", "Z")
            for index in range(stabilizers_per_type)
            for time_block in range(syndrome_rounds + 1)
        ]
        located = [detector for detector in located if detector is not None]
        assert sorted(located) == list(range(2 * syndrome_rounds * stabilizers_per_type))


def test_relabel_detectors_moves_each_column_to_its_target():
    """Check the direction of the column move on a small example."""
    detectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.uint8)
    relabelled = relabel_detectors(detectors, np.array([2, 0, 1]))
    assert relabelled.tolist() == [[0, 0, 1], [1, 0, 0]]


@needs_repository
@pytest.mark.parametrize("source_orientation", sorted(RELABELLING_TARGETS))
@pytest.mark.parametrize("code_distance", [3, 5])
def test_relabelled_circuit_has_the_error_mechanisms_of_the_target(source_orientation, code_distance):
    """Check that the relabelling maps every error mechanism onto one of the target with equal probability."""
    target_orientation = RELABELLING_TARGETS[source_orientation]
    source_settings = build_run_settings(code_distance, 0.003, source_orientation)
    target_settings = build_run_settings(code_distance, 0.003, target_orientation)
    for basis in ("X", "Z"):
        target_basis, permutation = build_type_exchange_permutation(
            source_orientation, target_orientation, code_distance, code_distance, basis
        )
        assert target_basis != basis
        source_table = build_error_table(build_repository_circuit(source_settings, basis), permutation)
        target_table = build_error_table(build_repository_circuit(target_settings, target_basis))
        comparison = compare_error_tables(source_table, target_table)
        assert comparison["only_in_source"] == 0 and comparison["only_in_target"] == 0
        assert comparison["largest_probability_difference"] < 1e-12


@needs_repository
def test_unrelated_orientations_are_refused():
    """Check that a pair without the exchange symmetry raises an error."""
    with pytest.raises(ValueError):
        build_type_exchange_permutation("O2", "O1", 3, 3, "X")


@needs_repository
def test_relabelled_sample_directory_swaps_basis_and_keeps_observables(tmp_path):
    """Check the files, the metadata and the shot order of a relabelled copy."""
    code_distance = 3
    detector_count = 2 * code_distance * (code_distance * code_distance - 1) // 2
    generator = np.random.default_rng(11)
    source = tmp_path / "source"
    source.mkdir()
    for basis in ("X", "Z"):
        shots = generator.integers(0, 2, size=(50, detector_count + 1)).astype(np.bool_)
        stim.write_shot_data_file(
            data=shots,
            path=str(source / f"samples_{basis}.dets"),
            format="dets",
            num_detectors=detector_count,
            num_observables=1,
        )
        metadata = {"num_detectors": detector_count, "num_observables": 1, "basis": basis, "code_rotation": "ZV"}
        (source / f"metadata_{basis}.json").write_text(json.dumps(metadata), encoding="utf-8")
    target_basis_of = write_relabelled_sample_directory(source, tmp_path / "relabelled", "O3", code_distance, code_distance)
    assert target_basis_of == {"X": "Z", "Z": "X"}
    for basis, target_basis in target_basis_of.items():
        source_detectors, source_observables = read_sample_file(source, basis)
        detectors, observables = read_sample_file(tmp_path / "relabelled", target_basis)
        _, permutation = build_type_exchange_permutation("O3", "O1", code_distance, code_distance, basis)
        assert np.array_equal(detectors[:, permutation], source_detectors)
        assert np.array_equal(observables, source_observables)
        metadata = json.loads((tmp_path / "relabelled" / f"metadata_{target_basis}.json").read_text())
        assert metadata["basis"] == target_basis and metadata["code_rotation"] == "XV"


@needs_repository
def test_correlated_second_stage_equals_correlated_matching_when_the_first_stage_is_empty():
    """Check the second-stage arithmetic when the residual is the input and the logical frame is zero."""
    run_settings = build_run_settings(3, 0.006)
    circuit = build_repository_circuit(run_settings, "X")
    detectors, _ = circuit.compile_detector_sampler(seed=5).sample(2000, separate_observables=True)
    detectors = detectors.astype(np.uint8)
    uncorrelated, _ = decode_with_pymatching(run_settings, detectors, "X", enable_correlations=False)
    correlated, _ = decode_with_pymatching(run_settings, detectors, "X", enable_correlations=True)
    combined = decode_residual_with_correlations(run_settings, "X", detectors, uncorrelated)
    assert np.array_equal(combined, np.asarray(correlated).reshape(-1))
    # A logical frame that the first stage sets must carry over unchanged.
    flipped = decode_residual_with_correlations(run_settings, "X", detectors, np.asarray(uncorrelated).reshape(-1) ^ 1)
    assert np.array_equal(flipped, combined ^ 1)


def test_extension_has_twenty_two_settings_that_the_worker_can_find():
    """Check the number, the roles, the pooled conditions and the lookup of the extension settings."""
    settings = list_extension_settings()
    names = [setting["name"] for setting in settings]
    assert len(settings) == 22 and len(set(names)) == 22
    roles = [setting["role"] for setting in settings]
    assert roles.count("correlated second stage") == 6
    assert roles.count("training-range distance") == 12
    assert roles.count("relabelled orientation") == 4
    parts = {}
    for setting in settings:
        if setting["role"] == "training-range distance":
            parts[setting["condition_setting"]] = parts.get(setting["condition_setting"], 0) + 1
    assert len(parts) == 6
    assert parts["d11_p0.003_O1_factor1"] == 4 and parts["d13_p0.003_O1_factor1"] == 4
    assert parts["d9_p0.003_O1_factor1"] == 1 and parts["d13_p0.006_O1_factor1"] == 1
    grid_names = {setting["name"] for setting in list_grid_settings()}
    for setting in settings:
        assert find_setting(setting["name"])["run_settings"] == setting["run_settings"]
        if setting["role"] == "relabelled orientation":
            assert setting["sample_setting"] in grid_names
            assert setting["run_settings"]["orientation"] == setting["target_orientation"]


def test_native_input_is_the_relabelled_input_with_exchanged_syndrome_channels():
    """Every syndrome cell of a native O3 or O2 input appears in the other channel of the relabelled input."""
    from src.orientation_relabelling import compare_native_and_relabelled_inputs

    for source_orientation in ("O3", "O2"):
        for basis in ("X", "Z"):
            summary = compare_native_and_relabelled_inputs(source_orientation, 5, basis)
            assert summary["x_channel_to_z_channel"]["matched_cells"] == 12
            assert summary["z_channel_to_x_channel"]["matched_cells"] == 12
            assert summary["x_channel_to_x_channel"]["matched_cells"] == 0
            assert summary["z_channel_to_z_channel"]["matched_cells"] == 0
            assert summary["x_channel_to_z_channel"]["row_and_column_displacements"] == {"0,1": 12}
