"""Decode the zeroed-observable sample copy of one setting with one arm and store the predictions."""

import argparse
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIRECTORY))

from src.decoding_pipeline import (  # noqa: E402
    BASES,
    ISING_THEN_PYMATCHING_MODE,
    PYMATCHING_ONLY_MODE,
    compute_sha256,
    decode_with_repository,
)
from src.experiment_grid import REPOSITORY_ARMS, find_setting  # noqa: E402


RECORDED_PACKAGES = ("torch", "stim", "PyMatching", "numpy", "scipy")


def read_processor_model():
    """Return the processor model that the operating system reports, or None."""
    processor_file = Path("/proc/cpuinfo")
    if processor_file.exists():
        for line in processor_file.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def describe_machine():
    """Return the node, its processor, the cores available to this job and the installed package versions."""
    available_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {
        "node": platform.node().split(".")[0],
        "machine": platform.machine(),
        "processor_model": read_processor_model(),
        "python": platform.python_version(),
        "available_cores": available_cores,
        "package_versions": {name: metadata.version(name) for name in RECORDED_PACKAGES},
    }


def parse_arguments():
    """Return the command-line arguments of one decoding job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-directory", required=True, help="folder with the zeroed-observable sample copy")
    parser.add_argument("--run-directory", required=True, help="folder for the predictions and logs of this run")
    parser.add_argument("--setting", required=True, help="setting name, for example d7_p0.003_O1_factor1")
    parser.add_argument("--arm", required=True, choices=sorted(REPOSITORY_ARMS))
    parser.add_argument("--shots", required=True, type=int, help="shots per basis")
    parser.add_argument("--threads", required=True, type=int, help="threads of each decoding process")
    parser.add_argument(
        "--second-extension",
        action="store_true",
        help="look the setting up in the second extension protocol",
    )
    parser.add_argument(
        "--third-extension",
        action="store_true",
        help="look the setting up in the third extension protocol",
    )
    parser.add_argument(
        "--fourth-extension",
        action="store_true",
        help="look the setting up in the fourth extension protocol",
    )
    parser.add_argument(
        "--correlated-second-stage",
        action="store_true",
        help="also store the predictions with correlated PyMatching as the second stage",
    )
    return parser.parse_args()


def main():
    """Decode both bases of one setting with one arm and write a run record."""
    arguments = parse_arguments()
    machine = describe_machine()
    # The allocation is recorded before any work.
    print(json.dumps(machine), flush=True)
    setting = find_setting(
        arguments.setting,
        second_extension=arguments.second_extension,
        third_extension=arguments.third_extension,
        fourth_extension=arguments.fourth_extension,
    )
    if arguments.third_extension or arguments.fourth_extension:
        # Each setting of the third and fourth extension protocols is one file pair with a fixed number of shots.
        assert arguments.shots == setting["shots_per_basis"], "the shots differ from the shots of the setting"
    sample_directory = Path(arguments.sample_directory).resolve()
    run_directory = Path(arguments.run_directory).resolve()
    checkpoint_name = REPOSITORY_ARMS[arguments.arm]
    checkpoint_path = None
    decode_mode = PYMATCHING_ONLY_MODE
    if checkpoint_name is not None:
        checkpoint_path = PROJECT_DIRECTORY / "models" / "full_precision" / checkpoint_name
        decode_mode = ISING_THEN_PYMATCHING_MODE
    results = decode_with_repository(
        decode_mode,
        setting["run_settings"],
        sample_directory,
        run_directory,
        arguments.shots,
        checkpoint_path=checkpoint_path,
        thread_count=arguments.threads,
        add_correlated_second_stage=arguments.correlated_second_stage and checkpoint_path is not None,
    )
    rebuilt_matcher_differences = None
    if arguments.correlated_second_stage and checkpoint_path is not None:
        # The second stage uses a rebuilt circuit; its matcher must reproduce the repository's own matching.
        rebuilt_matcher_differences = {
            basis: results[basis]["rebuilt_matcher_differences"] for basis in BASES
        }
    record = {
        "setting": arguments.setting,
        "arm": arguments.arm,
        "shots_per_basis": arguments.shots,
        "syndrome_rounds": setting["run_settings"]["syndrome_rounds"],
        "inference_batch_size": setting["run_settings"].get("inference_batch_size"),
        "threads": arguments.threads,
        "machine": machine,
        "checkpoint_sha256": compute_sha256(checkpoint_path) if checkpoint_path else None,
        "sample_sha256": {
            basis: compute_sha256(sample_directory / f"samples_{basis}.dets") for basis in BASES
        },
        "predictions_returned": {basis: int(len(results[basis]["predictions"])) for basis in BASES},
        "correlated_second_stage": rebuilt_matcher_differences is not None,
        "rebuilt_matcher_differences": rebuilt_matcher_differences,
        "residual_statistics": {basis: results[basis]["residual_statistics"] for basis in BASES},
        "matching_seconds": {basis: results[basis]["matching_seconds"] for basis in BASES},
        "timing": {basis: results[basis]["timing"] for basis in BASES},
    }
    with open(run_directory / "run_record.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    print(json.dumps(record["predictions_returned"]), flush=True)


if __name__ == "__main__":
    main()
