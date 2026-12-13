#!/bin/bash
#SBATCH --job-name=ospc-staffing
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.out

# Usage (from the project root, after: mkdir -p results/logs):
#   sbatch jobs/staffing.sbatch --workers 64 --replications 64 --calls 20000

set -euo pipefail

: "${SLURM_SUBMIT_DIR:?Submit this job from the project root with sbatch}"
cd "$SLURM_SUBMIT_DIR"
source "${OSPC_VENV:-$HOME/venv}/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Build the Cython kernel on this machine (no-op if already up to date).
python setup.py build_ext --inplace

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-unknown}  start: $(date --iso-8601=seconds)"
python -u runs/staffing.py "$@"
echo "end: $(date --iso-8601=seconds)"
