#!/bin/bash
#SBATCH --job-name=ospc-benchmark
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=results/logs/%x-%j.out

# Fail immediately on errors, unset variables, and failed command pipelines.
set -euo pipefail

: "${SLURM_SUBMIT_DIR:?Submit this job from the project root with sbatch}"
cd "$SLURM_SUBMIT_DIR"

if [[ ! -d results/logs ]]; then
    echo "ERROR: results/logs must exist before sbatch is submitted."
    echo "Run: mkdir -p results/logs"
    exit 1
fi

if [[ ! -f "${OSPC_VENV:-$HOME/venv}/bin/activate" ]]; then
    echo "ERROR: virtual environment not found at ${OSPC_VENV:-$HOME/venv}."
    echo "Create it and install requirements as described in README.md."
    exit 1
fi

source "${OSPC_VENV:-$HOME/venv}/bin/activate"

# Keep numerical libraries single-threaded; our code controls parallelism.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p results/csv

echo "=== OSPC benchmark ==="
echo "host: $(hostname)"
echo "start: $(date --iso-8601=seconds)"
echo "cpus: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "job: ${SLURM_JOB_ID:-unknown}"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core|Socket\(s\)' || true

echo "Arguments: $*"
python -u runs/benchmark.py "$@"

echo "end: $(date --iso-8601=seconds)"
