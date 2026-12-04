# NVIDIA Ising Quantum Decoding

We test NVIDIA's Ising pre-decoder for the rotated surface code at small code distances, in simulation.

## Questions

1. In NVIDIA's native layout and noise model, does the Ising pre-decoder followed by PyMatching give a different logical error rate from PyMatching alone on identical shots at d = 3, 5 and 7?
2. At d = 5 and 7, how does the improvement change when only the code orientation changes, and when only the noise model changes?

## Method

1. Stim generates surface-code memory experiments at d = 3, 5 and 7 (and at d = 9, 11 and 13 for the extensions) with the circuit generator and noise mapping of [NVIDIA/Ising-Decoding](https://github.com/NVIDIA/Ising-Decoding) (commit 12bbeb1).
2. All decoders read identical shots: uncorrelated and correlated PyMatching alone, and an Ising pre-decoder (Fast or Accurate checkpoint) followed by PyMatching.
3. We compare logical error rates with Wilson 95% intervals and a two-sided exact McNemar test with a Holm correction.
4. For the second question, we change only the code orientation, or only the noise model, and compare the improvement.
5. Three extensions go beyond the proposal; we chose them after the outcomes of both questions were known and froze their protocol before any run. E1 exchanges the X-type and Z-type stabilizer labels of the samples from the two failing orientations. E2 follows the pre-decoder with correlated PyMatching. E3 repeats the comparison at d = 9, 11 and 13, the distances that include those the checkpoints were trained on.
6. After a full reading of the paper of the models (arXiv:2604.12841) we froze a second extension protocol with five further pieces of work. E4 runs all decoders at d = 13 with 104 rounds, the setting of the vendor's headline value. E5 sweeps the error rate from 0.002 to 0.008 at d = 5, 9 and 13. E6 counts the detection events that the pre-decoder leaves and times the matching stage. E7 compares the network input in the failing orientations with the relabelled input. E8 sets our X-basis ratios next to the paper's tables. Several of our comparisons repeat statements of the paper; we report those as confirmations.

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

- **E1, relabelled orientations.** The two failing orientations differ from a working one only by the exchange of the X-type and Z-type stabilizers. After we relabelled the detectors of the same shots, Ising Fast made fewer errors than PyMatching alone in 8 of 8 conditions at d = 5 and 7, and the improvement ratio shows no difference from the working orientation in 4 of 4 settings (98.75% intervals contain 1). The loss in Question 2 is therefore removed by a relabelling of the detectors alone. This is consistent with models that were trained in one orientation and receive the two stabilizer types in exchanged roles; E7 below describes the network's input.
- **E2, correlated second stage.** With correlated PyMatching after the pre-decoder, Ising Fast made fewer errors than correlated PyMatching alone in none of 12 conditions at d = 3, 5 and 7, and more errors in 10. Secondary outcomes: Ising Accurate made fewer errors in none and more in 5; the correlated second stage showed no difference from the uncorrelated one in 12 of 12 conditions for both models at these distances.
- **E3, d = 9, 11 and 13.** Ising Fast made fewer errors than PyMatching alone in the 6 conditions at p = 0.006 and showed no difference in the 6 conditions at p = 0.003; at d = 13 and p = 0.003 its improvement ratio is 0.86 (95% interval 0.77 to 0.96). Secondary outcomes: Ising Accurate made fewer errors in 12 of 12 conditions; at d = 13 and p = 0.003 its ratio is 1.41 (1.24 to 1.60), and the interval contains the 1.53 of the vendor's blog post (a descriptive comparison; that value is for 104 rounds and 16-bit arithmetic, see E4). Correlated PyMatching alone made fewer errors than every pre-decoder arm in 12 of 12 conditions, with 0.12 to 0.74 times their errors; 3 of these comparisons are low-powered, because correlated PyMatching made fewer than 100 errors there. With a correlated second stage, 4 of 24 comparisons at d = 13 show a small difference from the uncorrelated one (3 improvements, 1 deterioration).

The paper of the models itself reports two of these outcomes: its Section VI.1 states that the Fast architecture improves on PyMatching for error rates of about 0.004 and above and that regimes exist at lower error rates in which it slightly underperforms, and its Section VI.2 that its models with correlated matching have a higher logical error rate than correlated matching alone. Our E3 results on these two points are confirmations with paired tests, both bases and intervals.

Second extension protocol (notebooks `stage4_*`, notes `results/stage4_*`):

- **E4, 104 rounds at d = 13.** At p = 0.003, Ising Accurate made fewer errors than PyMatching alone in both bases (131,072 shots per basis); its improvement ratio is 1.63 (95% interval 1.46 to 1.83). For both bases together, the interval contains the 1.53 of the blog post and excludes the 1.32 of the paper's Table 5 (X basis; d rounds, as far as the paper states). For the X basis alone our ratio is 1.84 (1.57 to 2.18), above both values. Secondary: Ising Fast showed no difference at p = 0.003 (ratio 1.05, 0.95 to 1.16, which contains the blog's 1.11 and excludes the paper's 0.91). At 13 rounds (E3) the intervals of both models contain the paper's values. So, for both bases together, each published pair lies inside our intervals at its own number of rounds, if the blog's 1.11 is for 104 rounds; the post states no rounds for it (descriptive). The per-round improvement of Ising Fast is larger at 104 than at 13 rounds (ratio of the two 1.22, 97.5% interval 1.03 to 1.45); for Ising Accurate the same comparison contains 1. Correlated PyMatching alone made fewer errors than every pre-decoder arm in 4 of 4 conditions. A control at 13 rounds found that the smaller batch size of these runs changed 0 of 524,288 predictions.
- **E5, error-rate sweep.** At d = 9 and at d = 13, Ising Fast made fewer errors than PyMatching alone at every error rate from 0.005 to 0.008 and showed no difference at 0.004, so the paper's statement of an improvement from about 0.004 is confirmed from 0.005 and undecided at 0.004. At d = 5 it made fewer errors in 14 of 14 conditions. Secondary: Ising Accurate made fewer errors than PyMatching alone in 38 of 40 conditions. Correlated PyMatching alone made fewer errors than every pre-decoder arm in every condition at d = 9 and 13, and its advantage grows with the distance and as the error rate falls (descriptive). The comparisons at the two lowest error rates of d = 9 and of d = 13 are low-powered, because the reference arm made fewer than 100 errors there. At d = 5, Ising Accurate and correlated PyMatching alone showed no difference in 14 of 14 conditions.
- **E6, residual detection events (descriptive).** The pre-decoders remove most detection events: at d = 13 with 13 rounds a factor of 41 (Fast) and 58 (Accurate) at p = 0.003, falling to 11 and 16 at p = 0.008; with 104 rounds at p = 0.003 a factor of 60 and 111. The processor time of the matching stage falls by a smaller factor, about 2 to 4 at d = 13 with 13 rounds (median 2.8; one value of 5.9). These are CPU times of PyMatching on a shared cluster node, without the pre-decoder; they do not test a speed or latency claim.
- **E7, network input (deterministic).** In the two failing orientations the repository gives the network the same detector values as the relabelled input of E1, but with the X-type and Z-type syndrome channels exchanged and most cells shifted by one column (24 of 24 cases, d = 3 to 13). This shows what the network receives, not how it uses it.
- **E8, published sizes (descriptive).** In 9 of 12 cells (d = 5, 9, 13; p = 0.003, 0.006; two models) the factor of the paper's Tables 4 and 5 lies above our 95% interval for the X basis; in 3 cells it lies inside. Where our intervals are narrow, our point estimates are 4 to 7% below the paper's. The paper gives no interval or shot count, and the released checkpoints are not necessarily the networks behind its tables.

The results hold for simulated noise from the repository's generator at d ≤ 13, with the released checkpoints evaluated in 32-bit arithmetic on a CPU. The comparisons with correlated PyMatching use the exact error model of the simulated noise. We made no measurement on a GPU and no statement on real-time decoding. The final report remains.
