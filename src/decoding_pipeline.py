"""Run the NVIDIA Ising-Decoding workflows on a CPU and collect per-shot predictions.

The decoders run in child processes that receive a minimal environment. Only the
evaluator functions in this module read the recorded logical observables.
"""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import stim

# --- Paths ---
PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
REPOSITORY_DIRECTORY = PROJECT_DIRECTORY / "external" / "Ising-Decoding"
REPOSITORY_CODE_DIRECTORY = REPOSITORY_DIRECTORY / "code"
REPOSITORY_COMMIT = "12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"

# --- Repository names ---
PYMATCHING_ONLY_MODE = "pymatching_only"
ISING_THEN_PYMATCHING_MODE = "ising_decoding_pymatching"
CORRELATED_SECOND_STAGE_NAME = "ising_decoding_correlated_pymatching_predictions"
CORRELATED_ALONE_NAME = "correlated_pymatching_predictions"
ORIENTATION_INTERNAL_NAMES = {"O1": "XV", "O2": "XH", "O3": "ZV", "O4": "ZH"}
TWO_QUBIT_PAULI_ERRORS = [
    "IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ",
]
BASES = ("X", "Z")
# The five groups of the 25 noise parameters; a noise-component change multiplies one group by a factor.
NOISE_PARAMETER_GROUPS = {
    "preparation": ("p_prep_X", "p_prep_Z"),
    "measurement": ("p_meas_X", "p_meas_Z"),
    "idle_during_gates": ("p_idle_cnot_X", "p_idle_cnot_Y", "p_idle_cnot_Z"),
    "idle_during_reset": ("p_idle_spam_X", "p_idle_spam_Y", "p_idle_spam_Z"),
    "two_qubit_gate": tuple(f"p_cnot_{pauli_pair}" for pauli_pair in TWO_QUBIT_PAULI_ERRORS),
}
MATCHER_WARM_UP_SHOTS = 64


def build_noise_model_parameters(physical_error_rate, preparation_and_measurement_factor=1.0, group_factors=None):
    """Return the 25 noise parameters of the repository's uniform depolarizing mapping, with optional group factors."""
    preparation_or_measurement = (
        2.0 * physical_error_rate / 3.0 * preparation_and_measurement_factor
    )
    idle_during_gates = physical_error_rate / 3.0
    idle_during_preparation = (
        2.0 * physical_error_rate / 3.0 - 4.0 * physical_error_rate**2 / 9.0
    )
    parameters = {
        "p_prep_X": preparation_or_measurement,
        "p_prep_Z": preparation_or_measurement,
        "p_meas_X": preparation_or_measurement,
        "p_meas_Z": preparation_or_measurement,
        "p_idle_cnot_X": idle_during_gates,
        "p_idle_cnot_Y": idle_during_gates,
        "p_idle_cnot_Z": idle_during_gates,
        "p_idle_spam_X": idle_during_preparation,
        "p_idle_spam_Y": idle_during_preparation,
        "p_idle_spam_Z": idle_during_preparation,
    }
    for pauli_pair in TWO_QUBIT_PAULI_ERRORS:
        parameters[f"p_cnot_{pauli_pair}"] = physical_error_rate / 15.0
    for group, factor in (group_factors or {}).items():
        for name in NOISE_PARAMETER_GROUPS[group]:
            parameters[name] *= float(factor)
    return {name: round(value, 12) for name, value in parameters.items()}


def build_run_settings(
    code_distance,
    physical_error_rate,
    orientation="O1",
    preparation_and_measurement_factor=1.0,
    syndrome_rounds=None,
    inference_batch_size=None,
    noise_group_factors=None,
):
    """Return the settings of one experimental condition; syndrome rounds equal the distance unless given."""
    settings = {
        "inference_batch_size": inference_batch_size,
        "code_distance": int(code_distance),
        "syndrome_rounds": int(code_distance if syndrome_rounds is None else syndrome_rounds),
        "orientation": orientation,
        "physical_error_rate": float(physical_error_rate),
        "preparation_and_measurement_factor": float(preparation_and_measurement_factor),
        "noise_model_parameters": build_noise_model_parameters(
            physical_error_rate, preparation_and_measurement_factor, noise_group_factors
        ),
    }
    if noise_group_factors:
        # Only the settings of a noise-component change carry this key, so earlier settings stay unchanged.
        settings["noise_group_factors"] = {group: float(factor) for group, factor in noise_group_factors.items()}
    return settings


def compute_sha256(path):
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_workflow_command(task, run_settings, run_directory):
    """Return the command that starts one repository workflow with the given settings."""
    command = [
        sys.executable,
        "-u",
        "code/workflows/run.py",
        "--config-name=config_public",
        f"workflow.task={task}",
        f"++exp_tag={Path(run_directory).name}",
        "++load_checkpoint=True",
        f"hydra.run.dir={run_directory}",
        f"distance={run_settings['code_distance']}",
        f"n_rounds={run_settings['syndrome_rounds']}",
        f"data.code_rotation={run_settings['orientation']}",
    ]
    for name, value in run_settings["noise_model_parameters"].items():
        command.append(f"data.noise_model.{name}={value}")
    if task == "inference" and run_settings.get("inference_batch_size") is not None:
        # A smaller batch keeps the activations of a run with many rounds inside the memory of a node.
        # The repository fixes its batch size, so its entry point starts through our launcher.
        launcher = [str(PROJECT_DIRECTORY / "src" / "repository_entry.py"), str(run_settings["inference_batch_size"])]
        command = command[:2] + launcher + command[3:]
    return command


def build_child_environment(shots, output_directory, extra_variables=None, thread_count=None):
    """Return the minimal environment that a repository workflow process receives."""
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "PYTHONPATH": str(REPOSITORY_CODE_DIRECTORY),
        # The repository forms its output paths from this folder; it holds the outputs of one run only.
        "PREDECODER_BASE_OUTPUT_DIR": str(output_directory),
        "PREDECODER_INFERENCE_NUM_SAMPLES": str(int(shots)),
        # The single-shot latency loop measures a quantity that this study does not use.
        "PREDECODER_INFERENCE_LATENCY_SAMPLES": "0",
        # Compilation and worker processes target CUDA hosts; both are off on the CPU.
        "PREDECODER_TORCH_COMPILE": "0",
        "PREDECODER_INFERENCE_NUM_WORKERS": "0",
    }
    if thread_count is not None:
        # A fixed thread count keeps a job inside the cores that the scheduler gave it.
        environment["OMP_NUM_THREADS"] = str(int(thread_count))
        environment["MKL_NUM_THREADS"] = str(int(thread_count))
    environment.update(extra_variables or {})
    return environment


def run_repository_workflow(
    task, run_settings, run_directory, shots, extra_variables=None, thread_count=None
):
    """Run one repository workflow in a child process and return its timing record."""
    run_directory = Path(run_directory)
    run_directory.mkdir(parents=True, exist_ok=True)
    command = build_workflow_command(task, run_settings, run_directory)
    environment = build_child_environment(shots, run_directory, extra_variables, thread_count)
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall_start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=REPOSITORY_DIRECTORY,
        env=environment,
        capture_output=True,
        text=True,
    )
    wall_seconds = time.perf_counter() - wall_start
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    log_name = f"{task}_{extra_variables.get('PREDECODER_DECODE_MODE', 'run')}" if extra_variables else task
    log_path = run_directory / f"{log_name}.log"
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(completed.stdout)
        handle.write(completed.stderr)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Workflow {task} failed with exit code {completed.returncode}; see {log_path}"
        )
    cpu_seconds = (
        usage_after.ru_utime + usage_after.ru_stime - usage_before.ru_utime - usage_before.ru_stime
    )
    return {
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
        "log_path": str(log_path.relative_to(PROJECT_DIRECTORY)),
    }


def generate_sample_files(run_settings, run_directory, shots):
    """Sample both bases with the repository generator and return the sample directory and digests."""
    timing = run_repository_workflow("generate_stim_data", run_settings, run_directory, shots)
    sample_directory = Path(run_directory) / "stim_samples"
    digests = {
        basis: compute_sha256(sample_directory / f"samples_{basis}.dets") for basis in BASES
    }
    return {"sample_directory": sample_directory, "sha256": digests, "timing": timing}


def read_sample_file(sample_directory, basis):
    """Return the detector array and the recorded observable array of one sample file."""
    sample_directory = Path(sample_directory)
    with open(sample_directory / f"metadata_{basis}.json", encoding="utf-8") as handle:
        metadata = json.load(handle)
    detector_count = int(metadata["num_detectors"])
    observable_count = int(metadata["num_observables"])
    shots = stim.read_shot_data_file(
        path=str(sample_directory / f"samples_{basis}.dets"),
        format="dets",
        num_detectors=detector_count,
        num_observables=observable_count,
    )
    shots = np.asarray(shots, dtype=np.uint8)
    return shots[:, :detector_count], shots[:, detector_count:]


def write_sample_directory_copy(source_directory, destination_directory, transform_observables):
    """Write a copy of both sample files with the same detectors and transformed observables."""
    source_directory = Path(source_directory)
    destination_directory = Path(destination_directory)
    destination_directory.mkdir(parents=True, exist_ok=True)
    for basis in BASES:
        detectors, observables = read_sample_file(source_directory, basis)
        new_observables = transform_observables(observables, basis)
        stim.write_shot_data_file(
            data=np.concatenate([detectors, new_observables], axis=1).astype(np.bool_),
            path=str(destination_directory / f"samples_{basis}.dets"),
            format="dets",
            num_detectors=detectors.shape[1],
            num_observables=new_observables.shape[1],
        )
        shutil.copyfile(
            source_directory / f"metadata_{basis}.json",
            destination_directory / f"metadata_{basis}.json",
        )
    return destination_directory


def write_blinded_sample_directory(source_directory, destination_directory):
    """Write the decoder-side copy of the sample files, with every observable set to zero."""
    return write_sample_directory_copy(
        source_directory,
        destination_directory,
        lambda observables, basis: np.zeros_like(observables),
    )


def write_shuffled_observable_directory(source_directory, destination_directory, seed):
    """Write a copy of the sample files with the observables permuted across shots."""
    generator = np.random.default_rng(seed)
    return write_sample_directory_copy(
        source_directory,
        destination_directory,
        lambda observables, basis: observables[generator.permutation(len(observables))],
    )


def decode_with_repository(
    decode_mode,
    run_settings,
    sample_directory,
    run_directory,
    shots,
    checkpoint_path=None,
    keep_residual_detectors=False,
    thread_count=None,
    add_correlated_second_stage=False,
):
    """Decode both bases with one repository mode and return predictions and timing per basis."""
    run_directory = Path(run_directory)
    results = {}
    for basis in BASES:
        output_directory = run_directory / f"decode_{basis}"
        variables = {
            "PREDECODER_STIM_SAMPLES_DIR": str(sample_directory),
            "PREDECODER_DECODE_MODE": decode_mode,
            "PREDECODER_DECODE_OUTPUT_DIR": str(output_directory),
            "PREDECODER_INFERENCE_MEAS_BASIS": basis,
        }
        if checkpoint_path is not None:
            variables["PREDECODER_SAFETENSORS_CHECKPOINT"] = str(checkpoint_path)
        timing = run_repository_workflow(
            "inference", run_settings, run_directory, shots, variables, thread_count
        )
        # The residual detector array is large; it is deleted as soon as it has been read.
        residual_path = output_directory / f"{basis}_predecoder_residual_detectors.npy"
        residual_detectors = None
        if residual_path.exists():
            if keep_residual_detectors or add_correlated_second_stage:
                residual_detectors = np.load(residual_path, mmap_mode="r").astype(np.uint8)
            residual_path.unlink()
        prediction_name = (
            "pymatching_predictions"
            if decode_mode == PYMATCHING_ONLY_MODE
            else "ising_decoding_pymatching_predictions"
        )
        predictions = np.load(output_directory / f"{basis}_{prediction_name}.npy")
        # Every mode also writes the PyMatching-only predictions for the detectors it read.
        pymatching_only_predictions = np.load(
            output_directory / f"{basis}_pymatching_predictions.npy"
        )
        correlated_predictions = None
        rebuilt_matcher_differences = None
        residual_statistics = None
        matching_seconds = None
        if add_correlated_second_stage:
            if residual_detectors is None:
                raise RuntimeError(f"basis {basis}: the run wrote no residual detectors for the second stage")
            matchers = build_matchers(run_settings, basis)
            detectors, _ = read_sample_file(sample_directory, basis)
            # The first call of a matcher builds its search graph; the timed calls come after it.
            warm_up_matchers(matchers, detectors[:MATCHER_WARM_UP_SHOTS])
            matching_seconds = {}
            correlated_predictions = decode_residual_with_correlations(
                run_settings, basis, residual_detectors, predictions, matchers, matching_seconds
            )
            np.save(output_directory / f"{basis}_{CORRELATED_SECOND_STAGE_NAME}.npy", correlated_predictions)
            # Both matchers also decode the original detectors: one must reproduce the repository's
            # own matching, the other is compared with correlated PyMatching of the evaluator.
            residual_statistics = summarize_residual_detectors(detectors, residual_detectors)
            if not keep_residual_detectors:
                residual_detectors = None
            rebuilt_predictions, matching_seconds["original_uncorrelated"] = decode_batch_with_timing(
                matchers[0], detectors, False
            )
            rebuilt_matcher_differences = int(
                (rebuilt_predictions != pymatching_only_predictions.reshape(-1)).sum()
            )
            correlated_alone, matching_seconds["original_correlated"] = decode_batch_with_timing(
                matchers[1], detectors, True
            )
            np.save(output_directory / f"{basis}_{CORRELATED_ALONE_NAME}.npy", correlated_alone)
        results[basis] = {
            "predictions": predictions.reshape(-1).astype(np.uint8),
            "pymatching_only_predictions": pymatching_only_predictions.reshape(-1).astype(np.uint8),
            "residual_detectors": residual_detectors,
            "correlated_second_stage_predictions": correlated_predictions,
            "rebuilt_matcher_differences": rebuilt_matcher_differences,
            "residual_statistics": residual_statistics,
            "matching_seconds": matching_seconds,
            "timing": timing,
        }
    return results


def build_repository_circuit(run_settings, basis):
    """Build the repository's noisy memory circuit for one condition and basis."""
    if str(REPOSITORY_CODE_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_CODE_DIRECTORY))
    from qec.noise_model import NoiseModel
    from qec.surface_code.memory_circuit import MemoryCircuit

    noise_model = NoiseModel.from_config_dict(dict(run_settings["noise_model_parameters"]))
    largest_probability = float(noise_model.get_max_probability())
    memory_circuit = MemoryCircuit(
        distance=run_settings["code_distance"],
        idle_error=largest_probability,
        sqgate_error=largest_probability,
        tqgate_error=largest_probability,
        spam_error=(2.0 / 3.0) * largest_probability,
        n_rounds=run_settings["syndrome_rounds"],
        basis=basis,
        code_rotation=ORIENTATION_INTERNAL_NAMES[run_settings["orientation"]],
        noise_model=noise_model,
        add_boundary_detectors=True,
    )
    memory_circuit.set_error_rates()
    return memory_circuit.stim_circuit


def decode_with_pymatching(run_settings, detectors, basis, enable_correlations):
    """Decode a detector array with PyMatching on the repository's detector error model."""
    import pymatching

    circuit = build_repository_circuit(run_settings, basis)
    error_model = circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    matcher = pymatching.Matching.from_detector_error_model(
        error_model, enable_correlations=enable_correlations
    )
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    predictions = matcher.decode_batch(detectors, enable_correlations=enable_correlations)
    timing = {
        "wall_seconds": time.perf_counter() - wall_start,
        "cpu_seconds": time.process_time() - cpu_start,
    }
    return np.asarray(predictions, dtype=np.uint8).reshape(-1), timing


def build_matchers(run_settings, basis):
    """Return the uncorrelated and the correlated PyMatching decoder of one condition's circuit."""
    import pymatching

    circuit = build_repository_circuit(run_settings, basis)
    error_model = circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    uncorrelated_matcher = pymatching.Matching.from_detector_error_model(
        error_model, enable_correlations=False
    )
    correlated_matcher = pymatching.Matching.from_detector_error_model(
        error_model, enable_correlations=True
    )
    return uncorrelated_matcher, correlated_matcher


def warm_up_matchers(matchers, detectors):
    """Decode a few shots with the uncorrelated and the correlated matcher before any timed call."""
    uncorrelated_matcher, correlated_matcher = matchers
    uncorrelated_matcher.decode_batch(detectors, enable_correlations=False)
    correlated_matcher.decode_batch(detectors, enable_correlations=True)


def decode_batch_with_timing(matcher, detectors, enable_correlations):
    """Decode a detector array with one matcher and return the predictions and the processor seconds used."""
    cpu_start = time.process_time()
    predictions = matcher.decode_batch(detectors, enable_correlations=enable_correlations)
    cpu_seconds = time.process_time() - cpu_start
    return np.asarray(predictions, dtype=np.uint8).reshape(-1), cpu_seconds


def summarize_residual_detectors(detectors, residual_detectors):
    """Return the counts of detection events before and after the pre-decoder."""
    residual_events_per_shot = np.asarray(residual_detectors).sum(axis=1, dtype=np.int64)
    return {
        "shots": int(detectors.shape[0]),
        "detectors_per_shot": int(detectors.shape[1]),
        "original_detection_events": int(np.asarray(detectors).sum(dtype=np.int64)),
        "residual_detection_events": int(residual_events_per_shot.sum()),
        "shots_without_residual_events": int((residual_events_per_shot == 0).sum()),
    }


def decode_residual_with_correlations(
    run_settings, basis, residual_detectors, final_predictions, matchers=None, matching_seconds=None
):
    """Return the predictions when correlated PyMatching replaces the second stage of a pre-decoder run."""
    uncorrelated_matcher, correlated_matcher = matchers or build_matchers(run_settings, basis)
    uncorrelated_stage, uncorrelated_seconds = decode_batch_with_timing(
        uncorrelated_matcher, residual_detectors, False
    )
    # The repository's prediction is the logical frame of the pre-decoder plus its uncorrelated second stage.
    logical_frame = np.asarray(final_predictions, dtype=np.uint8).reshape(-1) ^ uncorrelated_stage
    correlated_stage, correlated_seconds = decode_batch_with_timing(correlated_matcher, residual_detectors, True)
    if matching_seconds is not None:
        matching_seconds["residual_uncorrelated"] = uncorrelated_seconds
        matching_seconds["residual_correlated"] = correlated_seconds
    return logical_frame ^ correlated_stage


def write_untrained_checkpoint(model_identifier, destination_path, seed):
    """Write a half-precision checkpoint with a released architecture and untrained weights."""
    if str(REPOSITORY_CODE_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_CODE_DIRECTORY))
    import torch
    from export.safetensors_utils import _build_minimal_cfg, save_safetensors
    from model.factory import ModelFactory

    torch.manual_seed(seed)
    model = ModelFactory.create_model(_build_minimal_cfg(model_identifier))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(model.half(), str(destination_path), model_id=model_identifier, dtype="fp16")
    return parameter_count


def convert_checkpoint_to_full_precision(source_path, destination_path):
    """Write a copy of a checkpoint with the same weights stored as 32-bit floats."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    with safe_open(str(source_path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
    tensors = load_file(str(source_path), device="cpu")
    full_precision_tensors = {
        name: tensor.to(torch.float32) if tensor.is_floating_point() else tensor
        for name, tensor in tensors.items()
    }
    metadata["quant_format"] = "fp32"
    Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
    save_file(full_precision_tensors, str(destination_path), metadata=metadata)
    return metadata


def count_logical_errors(predictions, observables):
    """Return the number of shots whose prediction differs from the recorded observable."""
    return int((np.asarray(predictions).reshape(-1) != np.asarray(observables).reshape(-1)).sum())
