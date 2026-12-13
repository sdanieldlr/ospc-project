#!/bin/bash
#SBATCH --job-name=numpy-full
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source "${OSPC_VENV:-$HOME/venv}/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Node: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Start: $(date --iso-8601=seconds)"
echo "Commit: $(git rev-parse HEAD)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
lscpu
uptime

python -u - <<'PY'
import sys
import time
import runs.benchmark as benchmark

original = benchmark.run_sequential
original_check = benchmark.check_same_result

def timed_sequential(*args, **kwargs):
    print("Starting sequential reference", flush=True)
    start = time.perf_counter()
    result = original(*args, **kwargs)
    print(f"Sequential runtime: {time.perf_counter() - start:.6f} seconds")
    print(f"Sequential result: {result}")
    return result

def strict_check(reference, result, label):
    if not original_check(reference, result, label):
        raise RuntimeError(f"Correctness check failed: {label}")
    return True

benchmark.run_sequential = timed_sequential
benchmark.check_same_result = strict_check

sys.argv = [
    "benchmark.py",
    "--version", "numpy",
    "--mode", "strong",
    "--workers", "1", "2",
    "--replications", "2400",
    "--calls", "300000",
    "--reps", "5",
    "--batch-size", "512",
    "--seed", "42",
    "--tag", "full_comparison"
]

benchmark.main()
PY

echo "End: $(date --iso-8601=seconds)"
