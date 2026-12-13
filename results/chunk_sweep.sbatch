#!/bin/bash
#SBATCH --job-name=chunk-sweep
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
source "${OSPC_VENV:-$HOME/venv}/bin/activate"

python -u - <<'PY'
import os
import random
import time

from runs.benchmark import (
    run_sequential,
    check_same_result,
    run_info,
    save_csv,
    CSV_DIR,
)
from src.parallel_pool import run_parallel

workers = 32
chunks = [1, 2, 5, 10, 18, 19, 75]
repetitions = 5

params = dict(
    n_replications=2400,
    n_calls=300000,
    n_agents=9,
    arrival_rate=2.0,
    service_time=180,
    seed=42,
    target_wait=30,
)

print("Computing sequential reference...")
reference = run_sequential(**params)

def validate(result, chunk):
    if not check_same_result(reference, result, f"chunk={chunk}"):
        raise RuntimeError("Correctness check failed")
    assert result["n_calls"] == 720000000

print("Warming up configurations...")
for chunk in chunks:
    result = run_parallel(
        **params, workers=workers, chunksize=chunk
    )
    validate(result, chunk)

rows = []
rng = random.Random(42)
output = CSV_DIR / f"chunk_sweep_{os.environ['SLURM_JOB_ID']}.csv"

for rep in range(1, repetitions + 1):
    order = chunks.copy()
    rng.shuffle(order)

    for chunk in order:
        info = run_info()

        start = time.perf_counter()
        result = run_parallel(
            **params, workers=workers, chunksize=chunk
        )
        elapsed = time.perf_counter() - start

        validate(result, chunk)

        rows.append({
            "version": "pool",
            "mode": "strong",
            "workers": workers,
            "n_replications": params["n_replications"],
            "n_calls_per_replication": params["n_calls"],
            "chunksize": chunk,
            "batch_size": "",
            "repetition": rep,
            "seconds": round(elapsed, 6),
            "service_level": result["service_level"],
            "answered_within_target": result["answered_within_target"],
            "average_wait_sec": result["average_wait_sec"],
            **info,
        })

        save_csv(output, rows)
        print(f"Chunk={chunk}, rep={rep}, time={elapsed:.3f}s")

print("Chunk-size sweep completed.")
PY
