#!/bin/bash
#SBATCH --job-name=chunk-diagnostics
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
source "${OSPC_VENV:-$HOME/venv}/bin/activate"

echo "Commit: $(git rev-parse HEAD)"
echo "Node: $(hostname)"

python -u - <<'PY'
import os
import csv
import json
import random
from pathlib import Path

from src.parallel_pool import run_parallel
from runs.benchmark import run_info, check_same_result

chunks = [1, 2, 5, 10, 18, 19, 75]

params = dict(
    n_replications=2400,
    n_calls=300000,
    n_agents=9,
    arrival_rate=2.0,
    service_time=180,
    workers=32,
    seed=42,
    target_wait=30,
)

with open("results/csv/chunk_sweep_41972.csv") as f:
    reference = next(csv.DictReader(f))

reference["answered_within_target"] = int(
    reference["answered_within_target"]
)
reference["average_wait_sec"] = float(
    reference["average_wait_sec"]
)

output = Path(
    f"results/chunk_diagnostics_{os.environ['SLURM_JOB_ID']}.jsonl"
)

def execute(chunk):
    diagnostics = {}
    result = run_parallel(
        **params,
        chunksize=chunk,
        diagnostics=diagnostics,
    )
    assert check_same_result(reference, result, str(chunk))
    assert result["n_calls"] == 720000000
    assert diagnostics["total_replications"] == 2400
    return diagnostics

print("Warming up configurations...")
for chunk in chunks:
    execute(chunk)

rng = random.Random(42)

with output.open("w") as f:
    for rep in range(1, 6):
        order = chunks.copy()
        rng.shuffle(order)

        for chunk in order:
            info = run_info()
            diagnostics = execute(chunk)

            diagnostics.update(info)
            diagnostics["repetition"] = rep

            f.write(json.dumps(diagnostics) + "\n")
            f.flush()

            print(
                f"Chunk={chunk}, repetition={rep}, "
                f"active_fraction="
                f"{diagnostics['replication_active_fraction']:.4f}, "
                f"imbalance="
                f"{diagnostics['replication_imbalance_ratio']:.4f}"
            )

print("Worker diagnostics completed.")
PY
