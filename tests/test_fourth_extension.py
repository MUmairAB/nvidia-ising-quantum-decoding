"""Tests for the noise-component settings, the task limits and the orientation symmetries of the fourth extension protocol."""

import numpy as np

from src.decoding_pipeline import NOISE_PARAMETER_GROUPS, build_noise_model_parameters, build_run_settings
from src.experiment_grid import (
    list_fourth_extension_settings,
    list_fourth_extension_task_groups,
    list_grid_settings,
)
from src.orientation_relabelling import (
    build_symmetry_permutation,
    compare_symmetric_inputs,
    find_type_preserving_symmetries,
)


def test_group_factors_change_only_their_group():
    """Check that a group factor multiplies its own parameters and leaves the other parameters unchanged."""
    native = build_noise_model_parameters(0.003)
    assert sorted(name for names in NOISE_PARAMETER_GROUPS.values() for name in names) == sorted(native)
    for group, names in NOISE_PARAMETER_GROUPS.items():
        changed = build_noise_model_parameters(0.003, group_factors={group: 2.0})
        for name, value in native.items():
            expected = 2.0 * value if name in names else value
            assert abs(changed[name] - expected) < 1e-15, (group, name)


def test_earlier_settings_are_unchanged():
    """Check that settings without group factors hold no new key and that preparation and measurement times 5 match RQ2."""
    assert all("noise_group_factors" not in setting["run_settings"] for setting in list_grid_settings())
    both = build_noise_model_parameters(0.003, 5.0)
    separate = build_noise_model_parameters(0.003, group_factors={"preparation": 5.0, "measurement": 5.0})
    assert both == separate
    doubled = build_noise_model_parameters(0.003, group_factors={group: 2.0 for group in NOISE_PARAMETER_GROUPS})
    native_at_twice = build_noise_model_parameters(0.006)
    assert max(abs(doubled[name] - native_at_twice[name]) for name in doubled) < 1e-5


def test_fourth_extension_lists_its_settings_and_limits():
    """Check the 26 sample file pairs, the 78 tasks and the worst case of each tranche against the ceiling of 130."""
    settings = list_fourth_extension_settings()
    assert len(settings) == 26
    assert len({setting["name"] for setting in settings}) == 26
    assert sum(setting["experiment"] == "noise_components" for setting in settings) == 18
    assert all(setting["shots_per_basis"] == 131072 for setting in settings if setting["experiment"] == "precision")
    changed = [setting for setting in settings if setting["role"] == "noise component"]
    assert all(len(setting["run_settings"]["noise_group_factors"]) == 1 for setting in changed)
    groups = list_fourth_extension_task_groups()
    assert sum(len(group["tasks"]) for group in groups) == 78
    worst = {tranche: sum(group["worst_case_core_hours"] for group in groups if group["tranche"] == tranche) for tranche in (1, 2)}
    assert abs(worst[1] - 101.3333) < 1e-3 and abs(worst[2] - 82.6667) < 1e-3
    assert worst[1] <= 130 and 130 - worst[2] >= 47.3


def test_orientation_symmetries_keep_each_type():
    """Check that O4 maps onto O1 by a reflection and O3 by a rotation, with each stabilizer type kept."""
    for code_distance in (3, 5):
        assert "reflection of the rows" in find_type_preserving_symmetries("O4", "O1", code_distance)
        assert "rotation by 90 degrees" in find_type_preserving_symmetries("O3", "O1", code_distance)
        assert find_type_preserving_symmetries("O1", "O1", code_distance)[0] == "identity"
        permutation = build_symmetry_permutation("O4", "O1", code_distance, code_distance, "Z", "reflection of the rows")
        assert sorted(permutation.tolist()) == list(range(len(permutation)))


def test_identity_map_keeps_every_input_cell():
    """Check that the input comparison finds every cell in place when a shot is compared with itself."""
    summary = compare_symmetric_inputs("O1", "O1", 5, "X", "identity")
    assert summary["x_channel_to_x_channel"]["matched_cells"] == summary["x_channel_to_x_channel"]["occupied_cells"]
    assert summary["x_channel_to_x_channel"]["grid_transform"]["symmetry"] == "identity"
    assert summary["x_channel_to_x_channel"]["grid_transform"]["row_and_column_shift"] == (0, 0)
    assert summary["x_channel_to_z_channel"]["matched_cells"] == 0
    assert np.isfinite(build_run_settings(5, 0.003, noise_group_factors={"measurement": 2.0})["physical_error_rate"])
