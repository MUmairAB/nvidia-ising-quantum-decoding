"""Settings, names and folders of the experiment grid of the decoder comparison protocol."""

from pathlib import Path

from src.decoding_pipeline import PROJECT_DIRECTORY, build_run_settings

GRID_SHOTS_PER_BASIS = 262144
GRID_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "decoder_comparison_v1"
PRIMARY_DISTANCES = (3, 5, 7)
PRIMARY_ERROR_RATES = (0.003, 0.006)
CHANGED_SETTING_DISTANCES = (5, 7)
CHANGED_ORIENTATIONS = ("O2", "O3", "O4")
NOISE_CHANGE_FACTOR = 5.0
EXTENSION_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "decoder_extensions_v1"
TRAINING_RANGE_DISTANCES = (9, 11, 13)
POOLED_DISTANCES = (11, 13)
POOLED_ERROR_RATE = 0.003
POOLED_PARTS = 4
# Source orientation and the orientation whose circuit it equals after X and Z are exchanged.
RELABELLED_ORIENTATIONS = {"O2": "O4", "O3": "O1"}
SECOND_EXTENSION_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "decoder_extensions_v2"
SWEEP_SHOTS_PER_BASIS = 131072
SWEEP_DISTANCES = (5, 9, 13)
SWEEP_ERROR_RATES = (0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008)
# Too few logical errors are expected here for any comparison.
SWEEP_EXCLUDED = ((13, 0.002),)
SWEEP_POOLED = {(9, 0.002): 4}
MANY_ROUNDS_DISTANCE = 13
MANY_ROUNDS = 104
MANY_ROUNDS_SHOTS_PER_BASIS = 32768
MANY_ROUNDS_BATCH_SIZE = 256
BATCH_CONTROL_SAMPLE_SETTING = "d13_p0.006_O1_factor1"
MANY_ROUNDS_PARTS = {0.003: 4, 0.006: 1}
THIRD_EXTENSION_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "decoder_extensions_v3"
# Rounds of the sweep, as multiples of the code distance; one round count per multiple.
ROUNDS_SWEEP_MULTIPLES = (2, 4, 8)
ROUNDS_SWEEP_BATCH_SIZE = 256
# Shots per basis at twice the distance, for each distance and error rate; the count halves when the
# rounds double, so every point of a cell holds the same number of rounds in total.
ROUNDS_SWEEP_SHOTS_AT_TWICE_THE_DISTANCE = {
    (5, 0.003): 262144,
    (5, 0.006): 262144,
    (9, 0.003): 262144,
    (9, 0.006): 65536,
    (13, 0.006): 131072,
}
# The second extension protocol already holds this point (104 rounds at d = 13 and p = 0.006).
ROUNDS_SWEEP_EXISTING = ((13, 0.006, 8),)
ROUNDS_SWEEP_CORES_PER_TASK = 8
# Tranche, memory in GB and wall limit in minutes of a task, for each cell and arm. The wall limits bound the
# cost of a submission; the second tranche is submitted when the ceiling of the protocol allows it.
ROUNDS_SWEEP_TASK_LIMITS = {
    (5, 0.003): {"tranche": 1, "memory_gigabytes": 16, "wall_minutes": {"pymatching_only": 8, "ising_fast": 36, "ising_accurate": 48}},
    (5, 0.006): {"tranche": 1, "memory_gigabytes": 16, "wall_minutes": {"pymatching_only": 8, "ising_fast": 36, "ising_accurate": 48}},
    (9, 0.003): {"tranche": 2, "memory_gigabytes": 32, "wall_minutes": {"pymatching_only": 10, "ising_fast": 60, "ising_accurate": 82}},
    (9, 0.006): {"tranche": 1, "memory_gigabytes": 16, "wall_minutes": {"pymatching_only": 8, "ising_fast": 18, "ising_accurate": 26}},
    (13, 0.006): {"tranche": 1, "memory_gigabytes": 48, "wall_minutes": {"pymatching_only": 10, "ising_fast": 92, "ising_accurate": 160}},
}
# Decoding arms that run in a repository process, with the checkpoint each one loads.
REPOSITORY_ARMS = {
    "pymatching_only": None,
    "ising_fast": "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp32.safetensors",
    "ising_accurate": "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp32.safetensors",
}


def name_setting(code_distance, physical_error_rate, orientation, preparation_and_measurement_factor):
    """Return the folder name of one setting."""
    return (
        f"d{code_distance}_p{physical_error_rate:.3f}_{orientation}"
        f"_factor{preparation_and_measurement_factor:g}"
    )


def list_grid_settings():
    """Return the 14 settings of the protocol in a fixed order, each with its role and run settings."""
    settings = []

    def add(role, code_distance, physical_error_rate, orientation, factor):
        """Append one setting to the list."""
        settings.append(
            {
                "name": name_setting(code_distance, physical_error_rate, orientation, factor),
                "role": role,
                "run_settings": build_run_settings(
                    code_distance, physical_error_rate, orientation, factor
                ),
            }
        )

    for code_distance in PRIMARY_DISTANCES:
        for physical_error_rate in PRIMARY_ERROR_RATES:
            add("native layout and noise", code_distance, physical_error_rate, "O1", 1.0)
    for code_distance in CHANGED_SETTING_DISTANCES:
        for orientation in CHANGED_ORIENTATIONS:
            add("orientation change", code_distance, 0.003, orientation, 1.0)
    for code_distance in CHANGED_SETTING_DISTANCES:
        add("noise change", code_distance, 0.003, "O1", NOISE_CHANGE_FACTOR)
    return settings


def list_extension_settings():
    """Return the 22 settings of the extension protocol in a fixed order, each with its role and run settings."""
    settings = []
    for code_distance in PRIMARY_DISTANCES:
        for physical_error_rate in PRIMARY_ERROR_RATES:
            name = name_setting(code_distance, physical_error_rate, "O1", 1.0)
            settings.append(
                {
                    "name": name,
                    "role": "correlated second stage",
                    "condition_setting": name,
                    "run_settings": build_run_settings(code_distance, physical_error_rate, "O1", 1.0),
                }
            )
    for code_distance in TRAINING_RANGE_DISTANCES:
        for physical_error_rate in PRIMARY_ERROR_RATES:
            name = name_setting(code_distance, physical_error_rate, "O1", 1.0)
            # A condition with few expected errors pools several sample files of the usual size.
            pooled = physical_error_rate == POOLED_ERROR_RATE and code_distance in POOLED_DISTANCES
            for part in range(1, (POOLED_PARTS if pooled else 1) + 1):
                settings.append(
                    {
                        "name": name if part == 1 else f"{name}_part{part}",
                        "role": "training-range distance",
                        "condition_setting": name,
                        "part": part,
                        "run_settings": build_run_settings(code_distance, physical_error_rate, "O1", 1.0),
                    }
                )
    for code_distance in CHANGED_SETTING_DISTANCES:
        for source_orientation, target_orientation in RELABELLED_ORIENTATIONS.items():
            source_name = name_setting(code_distance, 0.003, source_orientation, 1.0)
            settings.append(
                {
                    "name": f"{source_name}_relabelled",
                    "role": "relabelled orientation",
                    "condition_setting": source_name,
                    "sample_setting": source_name,
                    "source_orientation": source_orientation,
                    "target_orientation": target_orientation,
                    # The relabelled copy is decoded with the settings of the target orientation.
                    "run_settings": build_run_settings(code_distance, 0.003, target_orientation, 1.0),
                }
            )
    return settings


def list_second_extension_settings():
    """Return the settings of the second extension protocol in a fixed order, each with its role and run settings."""
    settings = []

    def add(role, name, parts, shots, run_settings):
        """Append the sample files of one condition to the list."""
        for part in range(1, parts + 1):
            settings.append(
                {
                    "name": name if part == 1 else f"{name}_part{part}",
                    "role": role,
                    "condition_setting": name,
                    "part": part,
                    "shots_per_basis": shots,
                    "run_settings": run_settings,
                }
            )

    for code_distance in SWEEP_DISTANCES:
        for physical_error_rate in SWEEP_ERROR_RATES:
            if (code_distance, physical_error_rate) in SWEEP_EXCLUDED:
                continue
            add(
                "error-rate sweep",
                name_setting(code_distance, physical_error_rate, "O1", 1.0),
                SWEEP_POOLED.get((code_distance, physical_error_rate), 1),
                SWEEP_SHOTS_PER_BASIS,
                build_run_settings(code_distance, physical_error_rate, "O1", 1.0),
            )
    for physical_error_rate, parts in MANY_ROUNDS_PARTS.items():
        add(
            "many rounds",
            f"{name_setting(MANY_ROUNDS_DISTANCE, physical_error_rate, 'O1', 1.0)}_rounds{MANY_ROUNDS}",
            parts,
            MANY_ROUNDS_SHOTS_PER_BASIS,
            build_run_settings(
                MANY_ROUNDS_DISTANCE,
                physical_error_rate,
                "O1",
                1.0,
                syndrome_rounds=MANY_ROUNDS,
                inference_batch_size=MANY_ROUNDS_BATCH_SIZE,
            ),
        )
    return settings


def list_second_extension_controls():
    """Return the control runs of the second extension protocol, which decode existing sample copies."""
    return [
        {
            # One sample of the extension protocol is decoded again with the batch size of the many-rounds runs.
            "name": f"{BATCH_CONTROL_SAMPLE_SETTING}_batch{MANY_ROUNDS_BATCH_SIZE}",
            "role": "batch-size control",
            "sample_setting": BATCH_CONTROL_SAMPLE_SETTING,
            "shots_per_basis": GRID_SHOTS_PER_BASIS,
            "run_settings": build_run_settings(
                MANY_ROUNDS_DISTANCE, 0.006, "O1", 1.0, inference_batch_size=MANY_ROUNDS_BATCH_SIZE
            ),
        }
    ]


def name_rounds_setting(code_distance, physical_error_rate, syndrome_rounds):
    """Return the folder name of one setting of the rounds sweep."""
    return f"{name_setting(code_distance, physical_error_rate, 'O1', 1.0)}_rounds{syndrome_rounds}"


def list_third_extension_settings():
    """Return the settings of the third extension protocol (rounds sweep) in a fixed order."""
    settings = []
    for (code_distance, physical_error_rate), shots_at_twice in ROUNDS_SWEEP_SHOTS_AT_TWICE_THE_DISTANCE.items():
        for multiple in ROUNDS_SWEEP_MULTIPLES:
            if (code_distance, physical_error_rate, multiple) in ROUNDS_SWEEP_EXISTING:
                continue
            syndrome_rounds = multiple * code_distance
            name = name_rounds_setting(code_distance, physical_error_rate, syndrome_rounds)
            settings.append(
                {
                    "name": name,
                    "role": "rounds sweep",
                    "condition_setting": name,
                    "part": 1,
                    "shots_per_basis": shots_at_twice * 2 // multiple,
                    "run_settings": build_run_settings(
                        code_distance,
                        physical_error_rate,
                        "O1",
                        1.0,
                        syndrome_rounds=syndrome_rounds,
                        inference_batch_size=ROUNDS_SWEEP_BATCH_SIZE,
                    ),
                }
            )
    return settings


def list_third_extension_task_groups():
    """Return the job arrays of the rounds sweep: one per cell and arm, with its tranche, tasks, memory and wall limit."""
    groups = []
    for (code_distance, physical_error_rate), limits in ROUNDS_SWEEP_TASK_LIMITS.items():
        cell_settings = [
            setting
            for setting in list_third_extension_settings()
            if setting["run_settings"]["code_distance"] == code_distance
            and setting["run_settings"]["physical_error_rate"] == physical_error_rate
        ]
        for arm in REPOSITORY_ARMS:
            wall_minutes = limits["wall_minutes"][arm]
            groups.append(
                {
                    "name": f"rounds_sweep_d{code_distance}_p{physical_error_rate:.3f}_{arm}",
                    "arm": arm,
                    "tranche": limits["tranche"],
                    "memory_gigabytes": limits["memory_gigabytes"],
                    "wall_minutes": wall_minutes,
                    "tasks": [
                        {"setting": setting["name"], "shots_per_basis": setting["shots_per_basis"]}
                        for setting in cell_settings
                    ],
                    "worst_case_core_hours": len(cell_settings) * wall_minutes * ROUNDS_SWEEP_CORES_PER_TASK / 60.0,
                }
            )
    return groups


def find_setting(setting_name, second_extension=False, third_extension=False):
    """Return the setting with the given folder name, from the second or third extension protocol when asked."""
    if third_extension:
        for setting in list_third_extension_settings():
            if setting["name"] == setting_name:
                return setting
        raise KeyError(f"unknown setting {setting_name}")
    if second_extension:
        for setting in list_second_extension_settings() + list_second_extension_controls():
            if setting["name"] == setting_name:
                return setting
        raise KeyError(f"unknown setting {setting_name}")
    for setting in list_grid_settings() + list_extension_settings():
        if setting["name"] == setting_name:
            return setting
    raise KeyError(f"unknown setting {setting_name}")


def setting_directory(setting_name, grid_directory=GRID_DIRECTORY):
    """Return the folder that holds the samples and the runs of one setting."""
    return Path(grid_directory) / setting_name
