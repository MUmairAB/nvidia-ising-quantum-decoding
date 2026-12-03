"""Start the repository's entry point with an inference batch size that differs from its fixed default."""

import runpy
import sys

ENTRY_POINT = "code/workflows/run.py"


def main():
    """Set the batch size of the inference data loader in memory and run the repository's entry point."""
    batch_size = int(sys.argv[1])
    # The clone is not edited. The public configuration rejects a "test" section, so the value is set on
    # the configuration that the repository's own validation returns.
    import workflows.config_validator as config_validator

    apply_repository_defaults = config_validator.apply_public_defaults_and_model

    def apply_defaults_with_batch_size(configuration, model_specification):
        """Return the repository's merged configuration with the chosen inference batch size."""
        merged = apply_repository_defaults(configuration, model_specification)
        merged.test.dataloader.batch_size = batch_size
        return merged

    config_validator.apply_public_defaults_and_model = apply_defaults_with_batch_size
    sys.argv = [ENTRY_POINT] + sys.argv[2:]
    runpy.run_path(ENTRY_POINT, run_name="__main__")


if __name__ == "__main__":
    main()
