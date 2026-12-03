# NVIDIA Ising Quantum Decoding

We test NVIDIA's Ising pre-decoder for the rotated surface code at small code distances, in simulation.

## Questions

1. In NVIDIA's native layout and noise model, does the Ising pre-decoder followed by PyMatching give a different logical error rate from PyMatching alone on identical shots at d = 3, 5 and 7?
2. At d = 5 and 7, how does the improvement change when only the code orientation changes, and when only the noise model changes?

## Method

1. Stim generates surface-code memory experiments at d = 3, 5 and 7 (and at d = 9, 11 and 13 for an extension) with the circuit generator and noise mapping of [NVIDIA/Ising-Decoding](https://github.com/NVIDIA/Ising-Decoding) (commit 12bbeb1).
2. All decoders read identical shots: uncorrelated and correlated PyMatching alone, and an Ising pre-decoder (Fast or Accurate checkpoint) followed by PyMatching.
3. We compare logical error rates with Wilson 95% intervals and a two-sided exact McNemar test with a Holm correction.
4. For the second question, we change only the code orientation, or only the noise model, and compare the improvement.
5. Three extensions go beyond the proposal; we chose them after the outcomes of both questions were known and froze their protocol before any run. E1 exchanges the X-type and Z-type stabilizer labels of the samples from the two failing orientations. E2 follows the pre-decoder with correlated PyMatching. E3 repeats the comparison at d = 9, 11 and 13, the distances that include those the checkpoints were trained on.

## Layout

```
proposal/     Course proposal (Word)
notebooks/    Research code, as notebooks
src/          Importable modules that notebooks use
tests/        Pytest tests for src/
cluster/      Job worker, Slurm launcher and task lists for the decoding runs
configs/      Run settings, one dated JSON file per run
results/      Result notes and their JSON companions
```

`external/` (a local clone of NVIDIA/Ising-Decoding), `models/` (downloaded checkpoints) and `outputs/` (sample files and per-shot predictions) stay local.

## Setup

The project needs Python 3.11 to 3.13. All runs use the CPU.

1. Clone the NVIDIA repository at the pinned commit.

   ```bash
   git clone https://github.com/NVIDIA/Ising-Decoding.git external/Ising-Decoding
   git -C external/Ising-Decoding checkout 12bbeb1
   ```

2. Create the environment and install both requirement files. `requirements_lock.txt` lists the exact versions of our runs.

   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -r external/Ising-Decoding/code/requirements_public_inference.txt -r requirements.txt
   ```

3. Download the two checkpoint files. They are access-controlled: request access on both Hugging Face model pages first, then sign in. We use revisions 77b3a3f (Fast) and 6ee63c0 (Accurate).

   ```bash
   .venv/bin/hf auth login
   .venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Fast --revision 77b3a3f --include "*.safetensors" --local-dir models/
   .venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Accurate --revision 6ee63c0 --include "*.safetensors" --local-dir models/
   ```

4. Run the tests, then run a notebook from the top.

   ```bash
   .venv/bin/python -m pytest tests -q
   .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/stage1_01_qiskit_bit_flip_code.ipynb
   ```

## Notes on running without a GPU

- The repository's launcher `code/scripts/local_run.sh` stops when no NVIDIA GPU is present. `src/decoding_pipeline.py` starts the repository's Python entry point `code/workflows/run.py` directly, with the same arguments.
- The released checkpoints store half-precision weights. On a CPU that path is very slow, so we cast the weights to 32-bit floats and evaluate in full precision.
- The sample generator takes no seed. We identify each sample file by its SHA-256 digest.

## Status

The experiments are complete, December 2026. All counts, intervals and tests are in `results/`.

- **Question 1.** Ising Fast followed by PyMatching made fewer logical errors than PyMatching alone in all 8 conditions at d = 5 and 7, and in 2 of the 4 conditions at d = 3 (262,144 shots per condition; exact McNemar test with a Holm correction). Ising Accurate made fewer errors in all 12 conditions (secondary outcome). Against correlated PyMatching alone, the same test showed more errors for Ising Fast in 11 of 12 conditions and for Ising Accurate in 6 of 12, and fewer errors for neither in any condition.
- **Question 2.** At d = 5 and 7, two of the three changed orientations turn the improvement into a large loss: with Ising Fast, the pre-decoder arm makes 6 to 13 times the errors of PyMatching alone. In the third orientation we detected no reduction. Preparation and measurement errors that are five times larger also reduce the improvement. The repository's training configurations for both models use the unchanged orientation; we did not exclude a defect in the repository's own path for the two failing orientations.

Extensions beyond the proposal (notebooks `stage3_*`, notes `results/stage3_*`):

- **E1, relabelled orientations.** The two failing orientations differ from a working one only by the exchange of the X-type and Z-type stabilizers. After we relabelled the detectors of the same shots, Ising Fast made fewer errors than PyMatching alone in 8 of 8 conditions at d = 5 and 7, and the improvement ratio shows no difference from the working orientation in 4 of 4 settings (98.75% intervals contain 1). The loss in Question 2 is therefore removed by a relabelling of the detectors alone. This is consistent with models that were trained in one orientation and receive the two stabilizer types in exchanged roles; we did not inspect the network's inputs.
- **E2, correlated second stage.** With correlated PyMatching after the pre-decoder, Ising Fast made fewer errors than correlated PyMatching alone in none of 12 conditions at d = 3, 5 and 7, and more errors in 10. Secondary outcomes: Ising Accurate made fewer errors in none and more in 5; the correlated second stage showed no difference from the uncorrelated one in 12 of 12 conditions for both models at these distances.
- **E3, d = 9, 11 and 13.** Ising Fast made fewer errors than PyMatching alone in the 6 conditions at p = 0.006 and showed no difference in the 6 conditions at p = 0.003; at d = 13 and p = 0.003 its improvement ratio is 0.86 (95% interval 0.77 to 0.96). Secondary outcomes: Ising Accurate made fewer errors in 12 of 12 conditions; at d = 13 and p = 0.003 its ratio is 1.41 (1.24 to 1.60), and the interval contains the published 1.53 (a descriptive comparison: the published evaluation differs in arithmetic precision). Correlated PyMatching alone made fewer errors than every pre-decoder arm in 12 of 12 conditions, with 0.12 to 0.74 times their errors; 3 of these comparisons are low-powered, because correlated PyMatching made fewer than 100 errors there. With a correlated second stage, 4 of 24 comparisons at d = 13 show a small difference from the uncorrelated one (3 improvements, 1 deterioration).

The results hold for simulated noise from the repository's generator at d ≤ 13, with the released checkpoints evaluated in 32-bit arithmetic on a CPU. We did not measure decoding time. The analysis and the final report remain.
