# NVIDIA Ising Quantum Decoding

We test NVIDIA's Ising pre-decoders for the rotated surface code in simulation, first at small code distances (d = 3, 5 and 7) and then up to d = 13. A pre-decoder is a neural network that removes simple, local errors before a matching decoder, here PyMatching, corrects the rest. NVIDIA released two such models: Ising Fast, trained at d = 9, and Ising Accurate, trained at d = 13. An independent study (arXiv:2609.04557) found no advantage for them at d = 3, 5 and 7 after it mapped its data onto NVIDIA's layout. We test the models in NVIDIA's own simulated setup, and then change only the orientation or only the noise. This repository holds the code, run settings and results of a course project in quantum computing (December 2026).

## Main findings

All results come from simulated circuit-level noise, made with the circuit generator of [NVIDIA/Ising-Decoding](https://github.com/NVIDIA/Ising-Decoding) (commit 12bbeb1), at code distances d ≤ 13.

- **NVIDIA's own setup.** Both pre-decoders made fewer logical errors than PyMatching alone at d = 5 and 7. For Ising Fast at d = 5 and physical error rate p = 0.003, PyMatching alone made 1.38 times as many errors (95% interval 1.33 to 1.44). So a small code distance alone does not remove the advantage.
- **Code orientation.** NVIDIA's repository offers four orientations of the code, O1 to O4 (see below); its training settings use O1. In two of the three other orientations (O2 and O3), both pre-decoders made 5 to 15 times as many errors as PyMatching alone. When we swapped the X-type and Z-type labels of the detectors (the decoder's inputs, each comparing two consecutive measurements of one stabilizer), the improvement came back.
- **Noise.** Five times larger preparation and measurement errors also reduced the improvement.
- **Stronger baseline.** Correlated PyMatching, given the exact noise model, made fewer errors than both pre-decoders at d = 7 to 13. At d = 5, Ising Accurate showed no difference from it with T = d rounds and made fewer errors than it with 2d to 8d rounds (secondary).

![Improvement ratio of each pre-decoder in each orientation and under the noise change](figures/orientation_and_noise.png)

*Improvement ratio R (errors of PyMatching alone divided by errors with the pre-decoder) at d = 5 and 7, p = 0.003, both bases (524,288 shots per row). R > 1 means fewer errors with the pre-decoder. The axis is logarithmic; bars are 95% bootstrap intervals. "Relabelled" rows swap the X-type and Z-type detector labels. "Training orientation" means the orientation in the repository's training settings.*

## Research questions

1. **RQ1.** With NVIDIA's own layout and noise model, does a pre-decoder followed by PyMatching make fewer logical errors than PyMatching alone on the same simulated shots at d = 3, 5 and 7?
2. **RQ2.** At d = 5 and 7, how does the improvement change when we change only the code orientation, or only the noise model?

## The four code orientations

NVIDIA's repository supports four orientations of the same code, O1 to O4. In O1, the X-type boundary stabilizers (those on two qubits) sit on the left and right edges of the grid. O2 is O1 mirrored across a diagonal, so these stabilizers sit on the top and bottom edges. O3 is O1, and O4 is O2, with every X-type and Z-type stabilizer swapped. The repository's training settings for both models use O1.

![The rotated surface code at d = 5 in orientations O1 and O3](figures/lattice.png)

*The rotated surface code at d = 5 in O1 and O3. Squares are stabilizers on four qubits, half-discs are stabilizers on two qubits at the boundary, and dots are data qubits.*

## Method

- **Shots.** A shot is one run of a memory experiment: prepare the data qubits, measure all stabilizers for T rounds (T = d unless stated), and measure the data qubits. Each setting runs in two bases: the data qubits are prepared and measured in the X basis or in the Z basis. A logical error is a shot in which the decoder predicts the wrong value of the logical observable. One physical error rate p sets the 25 parameters of the repository's noise model. RQ1 uses d = 3, 5 and 7, p = 0.003 and 0.006, and both bases: 12 conditions of 262,144 shots each.
- **Decoders.** All decoders decode the same shots. PyMatching alone (uncorrelated matching) is the reference. Ising Fast and Ising Accurate are each followed by PyMatching, with the released weights evaluated in 32-bit arithmetic on a CPU. Correlated PyMatching alone is a stronger baseline: it makes a second matching pass with edge weights updated from the first pass. Both PyMatching decoders get the exact noise model of the simulation; a decoder on a real device would have only an estimate.
- **Statistics.** We compare two decoders with the two-sided exact McNemar test on the shots where only one of them is wrong, with a Holm correction within each group of conditions. For a setting with its two bases, "confirmed" means an improvement in at least one basis and a deterioration in none; "undecided" means no difference in both bases, or one of each. The improvement ratio R is the errors of PyMatching alone divided by the errors with the pre-decoder, with both bases added. Intervals for R are 95% paired bootstrap intervals; intervals for error rates are Wilson intervals. To compare runs with different numbers of rounds, we convert the error rate per shot, p_L, to a rate per round, ε = (1 − (1 − 2 p_L)^(1/T)) / 2. The per-round improvement ratio uses these rates.
- **Protocols.** Before each set of decoding runs, we wrote and fixed a protocol with the hypotheses and decision rules. Two analyses that run no decoder are exceptions: we did E7, and saw point estimates of E10, before their protocols were fixed. We chose the experiments beyond RQ1 and RQ2 after we saw the earlier results.
- **Compute.** The decoding runs (PyMatching alone and both pre-decoders) used CPU nodes of the Fir cluster of the Digital Research Alliance of Canada (504 core-hours) and one short GPU job. Everything else ran on a laptop.

## Results by experiment

Each experiment has a notebook in `notebooks/` and its numbers in a JSON file in `results/` with the same stage prefix.

| Experiment | Main result | Notebook |
|---|---|---|
| RQ1: NVIDIA's own setup, d = 3, 5, 7 | Ising Fast made fewer errors in all 8 conditions at d = 5 and 7 and in 2 of 4 at d = 3; Ising Accurate in all 12. | `stage2_02` |
| RQ2: orientation and noise, d = 5, 7 | In O2 and O3, R of Ising Fast fell to 0.075 to 0.165; in O4 we found no reduction. With preparation and measurement errors × 5, R of Ising Fast fell to 1.01 (d = 5) and 0.82 (d = 7), and R of Ising Accurate to 1.17 and 1.10. | `stage2_03` |
| E1: relabelled orientations | After swapping the X-type and Z-type detector labels of the O2 and O3 shots, Ising Fast made fewer errors than PyMatching alone in 8 of 8 conditions (R 1.17 to 1.37). | `stage3_01` |
| E2: correlated second stage | Ising Fast followed by correlated PyMatching made more errors than correlated PyMatching alone in 10 of 12 conditions at d ≤ 7, and fewer in none. A correlated instead of an uncorrelated second stage showed no difference in 12 of 12 conditions (secondary). | `stage3_02` |
| E3: d = 9, 11, 13 | Ising Fast made fewer errors at p = 0.006 (R about 1.2) and showed no difference in the tests at p = 0.003 (at d = 13, R = 0.86 with a 95% interval of 0.77 to 0.96); Ising Accurate made fewer errors in 12 of 12 conditions. Correlated PyMatching alone made fewer errors than both in 12 of 12. | `stage3_03` |
| E4: 104 rounds at d = 13 | At p = 0.003, Ising Accurate made fewer errors than PyMatching alone in both bases, with R = 1.63 (1.46 to 1.83) for both bases together. This interval contains the 1.53 in NVIDIA's blog post, which does not state its basis; the X basis alone gives 1.57 to 2.18 (descriptive). | `stage4_02` |
| E5: error rate from 0.002 to 0.008 | Ising Fast improved at every p at d = 5. At d = 9 and 13 the improvement was confirmed from p = 0.005 and undecided at p = 0.004 and below (d = 13 starts at p = 0.003). | `stage4_03` |
| E6: detection events left (descriptive) | At d = 13, 104 rounds and p = 0.003, the pre-decoders reduced the detection events by a factor of 60 (Ising Fast) and 111 (Ising Accurate). | `stage4_02` |
| E7: network input (no network run) | In O2 and O3, the network receives the values of the relabelled shots with the X-type and Z-type input channels of the network swapped (24 of 24 cases, d = 3 to 13). | `stage4_01` |
| E8: comparison with NVIDIA's tables (descriptive) | In 9 of 12 cells (distance, error rate and model), the paper's improvement factor lies above our 95% interval for the X basis; in 3 it lies inside. | `stage4_04` |
| E9: number of rounds, T = d to 8d | At d = 5 and 9, the per-round improvement is 14 to 27% larger at 8d rounds than at d rounds (both models, both error rates; all eight 99.375% intervals above 1). | `stage5_01` |
| E10: error suppression factor (exploratory) | The suppression factor is how much the error per round falls when d grows by 2. The pre-decoders change the suppression factor of PyMatching by at most 6% upward and lower it by up to 22% at low p; correlated PyMatching raises it by 15 to 62% (the 62% is low-powered). | `stage5_02` |
| E11: orientation O4 (no network run) | O1 and O4 put the X-type boundary stabilizers on the left and right edges, O2 and O3 on the top and bottom. In RQ2, the pre-decoders kept their improvement only in the first two. This is an agreement over four orientations, not a tested cause. | `stage7_01` |
| E12: one noise group at a time | Preparation errors × 5 alone, or measurement errors × 5 alone, reduced the improvement of Ising Fast by 10 to 13% at d = 5 and 18 to 19% at d = 7, beyond the effect of the higher error rate (see the figure below). No single group × 2 reduced it at both distances. | `stage7_02` |
| E13: repeat at p = 0.004 | With four times the shots, Ising Fast improved at d = 9 (R = 1.12, 1.08 to 1.15) and stayed undecided at d = 13 (R = 1.01, 0.95 to 1.07). | `stage7_03` |
| E14: 16-bit models on a GPU | At d = 5 and 7, error counts match our 32-bit CPU results within 0.1% (ratios 1.0001 and 0.9997). | `stage7_05`; GPU job: `cluster/decode_sixteen_bit.py` |

Checks: the Qiskit examples of the bit-flip code and the d = 3 surface code (`stage1_01`, `stage5_03`), the pipeline and checkpoint checks (`stage1_02`, `stage1_03`), and the cluster control and further checks (`stage2_01`, `stage2_04`). The `_00` notebook of each stage generates the samples and records their digests before any decoding. `stage6_01` draws the figures; the images in `figures/` are copies of six of them.

## Figures

![Logical error rate per round against code distance](figures/error_rate_by_distance.png)

*Logical error rate per round of each decoder against the code distance, T = d, orientation O1, both bases (524,288 shots per point; 2,097,152 at d = 11 and 13 for p = 0.003). Bars are 95% Wilson intervals. "PyMatching" is PyMatching alone; each pre-decoder is followed by PyMatching.*

![Improvement ratio against physical error rate at d = 5, 9 and 13](figures/error_rate_sweep.png)

*Improvement ratio R against the physical error rate p (E5), T = d, orientation O1, both bases, with 95% bootstrap intervals.*

![Level-matched ratio for each noise group at d = 5 and 7](figures/noise_components.png)

*E12: R under the changed noise divided by R under the original noise at the same error rate of PyMatching alone (level-matched ratio S). S < 1 means that the change lowers the improvement by more than its higher error rate explains. Each change multiplies one group of noise parameters by 2 or 5, from p = 0.003, at d = 5 and 7. Bars are 99.64% bootstrap intervals (a correction for 14 values). Open markers: both groups × 5, the noise change of RQ2 (descriptive).*

![Per-round improvement ratio against the number of rounds at d = 5, 9 and 13](figures/rounds_sweep.png)

*E9: per-round improvement ratio against the number of rounds T, at p = 0.003 (solid lines, filled markers) and 0.006 (dotted lines, open markers), both bases, orientation O1. Bars are 95% bootstrap intervals. "Bulk" is the per-round improvement from a fit of the error rate against T, which leaves out the effect of the first and last rounds.*

## Limitations

- All results come from simulated circuit-level noise at d ≤ 13, p from 0.002 to 0.008, and up to 8d rounds. They say nothing about real hardware or decoding speed.
- We changed the orientation only inside NVIDIA's simulator. We did not test the layout mapping or the device data of the independent study that found no advantage (arXiv:2609.04557).
- The experiments beyond RQ1 and RQ2 were chosen after the earlier results were known. Tests are corrected within each group of conditions, not across groups.
- The released models may differ from the networks behind the tables in NVIDIA's paper (arXiv:2604.12841).

## Layout

```
proposal/     Build files of the course proposal
notebooks/    Research code, as notebooks
src/          Importable modules that notebooks use
tests/        Pytest tests for src/
cluster/      Job worker, Slurm launcher and task lists for the decoding runs
configs/      Run settings, one dated JSON file per run
results/      Result files (JSON)
figures/      Figures of this README
```

`external/` (a local clone of NVIDIA/Ising-Decoding), `models/` (downloaded checkpoints), `outputs/` (sample files and per-shot predictions) and `docs/` (the protocols) stay local.

## Setup

We used Python 3.11; NVIDIA's repository supports Python 3.11 to 3.13. All decoding runs use the CPU; only the 16-bit check (E14) needs an NVIDIA GPU.

1. Clone the NVIDIA repository at the pinned commit.

   ```bash
   git clone https://github.com/NVIDIA/Ising-Decoding.git external/Ising-Decoding
   git -C external/Ising-Decoding checkout 12bbeb1
   ```

2. Create the environment and install both requirement files. `requirements_lock.txt` lists the exact versions of our laptop environment (Python 3.11.16, torch 2.15.0). The cluster runs used Python 3.11.5, torch 2.14.1 and numpy 2.4.2; the manifests in `configs/` record both.

   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -r external/Ising-Decoding/code/requirements_public_inference.txt -r requirements.txt
   ```

3. Download the two checkpoint files. Access is controlled: request access on both Hugging Face model pages first, then sign in. We use revisions 77b3a3f (Fast) and 6ee63c0 (Accurate).

   ```bash
   .venv/bin/hf auth login
   .venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Fast --revision 77b3a3f --include "*.safetensors" --local-dir models/
   .venv/bin/hf download nvidia/Ising-Decoder-SurfaceCode-1-Accurate --revision 6ee63c0 --include "*.safetensors" --local-dir models/
   ```

4. Run the tests, then run a notebook from the top. `stage1_01` and `stage5_03` (the Qiskit examples) need only this setup. Most other notebooks also read the local `outputs/` and `docs/protocol/` folders; they are stored with the outputs of our runs.

   ```bash
   .venv/bin/python -m pytest tests -q
   .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/stage1_01_qiskit_bit_flip_code.ipynb
   ```

## Notes on running without a GPU

- The repository's launcher `code/scripts/local_run.sh` stops when no NVIDIA GPU is present. `src/decoding_pipeline.py` starts the repository's Python entry point `code/workflows/run.py` directly, with the same arguments.
- The released checkpoints store 16-bit weights. On a CPU that path is very slow, so we cast the weights to 32-bit floats. E14 shows that, at d = 5 and 7, this changes the error counts by less than 0.1%. We did not test it at d = 9 to 13.
- The sample generator takes no seed. We identify each sample file by its SHA-256 digest.
