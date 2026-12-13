#!/bin/bash
#SBATCH --job-name=ospc-smoke
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail

: "${SLURM_SUBMIT_DIR:?Submit this job from the project root with sbatch}"
cd "$SLURM_SUBMIT_DIR"

if [[ ! -f "${OSPC_VENV:-$HOME/venv}/bin/activate" ]]; then
    echo "ERROR: virtual environment not found at ${OSPC_VENV:-$HOME/venv}."
    exit 1
fi

source "${OSPC_VENV:-$HOME/venv}/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p results/csv
start_seconds=$SECONDS

echo "=== OSPC smoke test ==="
echo "host: $(hostname)  start: $(date --iso-8601=seconds)"
echo "cpus: ${SLURM_CPUS_PER_TASK:-unknown}"

echo "--- Build Cython extension ---"
python setup.py build_ext --inplace

echo "--- Run complete test suite ---"
python -m pytest -q --tb=short

# Small but non-trivial end-to-end correctness runs for every implementation.
SMALL=(--replications 12 --calls 2000 --reps 1 --agents 9 --seed 42 --tag smoke)

echo "--- Smoke: process pool ---"
python -u runs/benchmark.py --version pool --mode strong --workers 1 4 "${SMALL[@]}"

echo "--- Smoke: NumPy ---"
python -u runs/benchmark.py --version numpy --mode strong --workers 1 4 --batch-size 4 "${SMALL[@]}"

echo "--- Smoke: Cython ---"
python -u runs/benchmark.py --version cython --mode strong --workers 1 4 "${SMALL[@]}"

elapsed=$((SECONDS - start_seconds))

if (( elapsed >= 300 )); then
    echo "ERROR: smoke test exceeded the 5-minute target (${elapsed}s)."
    exit 1
fi

echo "=== Smoke test passed in ${elapsed}s ==="
echo "end: $(date --iso-8601=seconds)"
