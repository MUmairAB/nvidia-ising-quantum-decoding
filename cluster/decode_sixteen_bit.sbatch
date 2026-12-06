#!/bin/bash
#SBATCH --job-name=sixteen_bit_check
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out

# Decode four zeroed sample copies with the released 16-bit checkpoints on one GPU (E14 of the fourth extension protocol).
# Submit from the project folder, with the account, the GPU, the memory and the wall limit on the command line:
#   sbatch --account=<account> --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1 --mem=32G --time=60 cluster/decode_sixteen_bit.sbatch

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
module load python/3.11
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python cluster/decode_sixteen_bit.py
