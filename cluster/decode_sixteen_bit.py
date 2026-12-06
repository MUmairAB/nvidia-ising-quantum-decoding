"""Decode four zeroed sample copies of the first protocol with the released 16-bit checkpoints on one GPU (E14)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIRECTORY))

import torch  # noqa: E402

import src.decoding_pipeline as pipeline  # noqa: E402
from src.decoding_pipeline import BASES, ISING_THEN_PYMATCHING_MODE, compute_sha256, decode_with_repository  # noqa: E402
from src.experiment_grid import FOURTH_EXTENSION_DIRECTORY, GRID_DIRECTORY, find_setting  # noqa: E402

SETTINGS = ("d5_p0.003_O1_factor1", "d5_p0.006_O1_factor1", "d7_p0.003_O1_factor1", "d7_p0.006_O1_factor1")
SHOTS_PER_BASIS = 262144
CHECKPOINTS = {
    "ising_fast": "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors",
    "ising_accurate": "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors",
}
# Device and library variables that a repository process needs to reach the GPU of this job; they carry no sample data.
PASSED_VARIABLES = ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")


def build_child_environment_with_device(shots, output_directory, extra_variables=None, thread_count=None):
    """Return the minimal environment of a repository process with the device and library variables of this job."""
    environment = ORIGINAL_BUILD_CHILD_ENVIRONMENT(shots, output_directory, extra_variables, thread_count)
    for name in PASSED_VARIABLES:
        if name in os.environ:
            environment[name] = os.environ[name]
    return environment


def child_sees_gpu():
    """Return whether a process started with the environment of a repository process sees a GPU."""
    completed = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.is_available())"],
        env=pipeline.build_child_environment(1, PROJECT_DIRECTORY, thread_count=8),
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() == "True"


def main():
    """Decode every setting with both 16-bit checkpoints and write one run record per run."""
    assert torch.cuda.is_available(), "this job has no GPU"
    gpu_name = torch.cuda.get_device_name(0)
    print(json.dumps({"gpu": gpu_name, "torch": torch.__version__, "node": os.uname().nodename.split(".")[0]}), flush=True)
    pipeline.build_child_environment = build_child_environment_with_device
    assert child_sees_gpu(), "a repository process does not see the GPU"
    for setting_name in SETTINGS:
        setting = find_setting(setting_name)
        sample_directory = GRID_DIRECTORY / setting_name / "samples_blinded"
        for model, checkpoint_name in CHECKPOINTS.items():
            checkpoint_path = PROJECT_DIRECTORY / "models" / checkpoint_name
            run_directory = FOURTH_EXTENSION_DIRECTORY / "sixteen_bit" / setting_name / model
            start = time.perf_counter()
            results = decode_with_repository(
                ISING_THEN_PYMATCHING_MODE, setting["run_settings"], sample_directory, run_directory,
                SHOTS_PER_BASIS, checkpoint_path=checkpoint_path, thread_count=8,
            )
            log_text = "".join(path.read_text(errors="replace") for path in sorted(run_directory.glob("*.log")))
            record = {
                "setting": setting_name,
                "arm": model,
                "shots_per_basis": SHOTS_PER_BASIS,
                "gpu": gpu_name,
                "torch": torch.__version__,
                "library_path_added": "LD_LIBRARY_PATH" in os.environ,
                "passed_variables": [name for name in PASSED_VARIABLES if name in os.environ],
                "checkpoint_sha256": compute_sha256(checkpoint_path),
                "sample_sha256": {basis: compute_sha256(sample_directory / f"samples_{basis}.dets") for basis in BASES},
                "predictions_returned": {basis: int(len(results[basis]["predictions"])) for basis in BASES},
                "timing": {basis: results[basis]["timing"] for basis in BASES},
                "wall_seconds": time.perf_counter() - start,
                "log_lines_on_precision_and_device": [
                    line.strip() for line in log_text.splitlines()
                    if "dtype" in line or "float16" in line or "fp16" in line.lower() or "cuda" in line.lower()
                ][:20],
            }
            with open(run_directory / "run_record.json", "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2)
            print(json.dumps({"setting": setting_name, "arm": model, "predictions": record["predictions_returned"], "seconds": round(record["wall_seconds"])}), flush=True)


ORIGINAL_BUILD_CHILD_ENVIRONMENT = pipeline.build_child_environment

if __name__ == "__main__":
    main()
