#!/bin/bash
#SBATCH --job-name=erlang-validation
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --output=results/logs/erlang-validation-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
source "${OSPC_VENV:-$HOME/venv}/bin/activate"

python -m runs.erlang_validation \
    --replications 20 \
    --calls 200000 \
    --warmup 10000 \
    --output results/csv/erlang_validation_cluster.csv
