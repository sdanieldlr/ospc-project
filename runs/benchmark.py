"""Benchmark: runtime of the simulation versions (pool, numpy, cython).

Run from the project root (the folder that contains src/ and runs/):

    python runs/benchmark.py --version pool --mode strong --workers 1 2 4 --replications 64 --calls 20000 --reps 5
    python runs/benchmark.py --version numpy --mode strong --workers 1 2 4 --batch-size 32 --replications 64 --calls 20000
    python runs/benchmark.py --version pool --mode weak --workers 1 2 4 --replications-per-worker 8 --calls 20000

Output: results/csv/<mode>_<version><tag>[_<slurm job id>].csv, one row per timed run.
Plots and tables are made by analysis/make_figures.py, not here.
"""

import argparse
import csv
import importlib
import math
import os
import socket
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# Make "import src..." work when the file is run as `python runs/benchmark.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from numpy.random import SeedSequence  # noqa: E402

from src.parallel_pool import _simulate_one  # noqa: E402  (used for the sequential reference)

CSV_DIR = ROOT / "results" / "csv"

# Columns required by the common rules, in this order.
COLUMNS = [
    "version", "mode", "workers", "n_replications", "n_calls_per_replication",
    "chunksize", "batch_size", "repetition", "seconds", "service_level",
    "answered_within_target", "average_wait_sec", "node", "slurm_job_id", "date", "load1",
]

# version -> (module, function). The module is imported only when that version is chosen.
VERSIONS = {
    "pool": ("src.parallel_pool", "run_parallel"),
    "numpy": ("src.parallel_numpy", "run_numpy"),
    "cython": ("src.parallel_cython", "run_cython"),
}


def load_version(version):
    module_name, func_name = VERSIONS[version]
    try:
        return getattr(importlib.import_module(module_name), func_name)
    except ImportError as err:
        sys.exit(f"Cannot load version '{version}' ({module_name}): {err}. "
                 "Is the file merged, and for cython, built (python setup.py build_ext --inplace)?")


def run_sequential(n_replications, n_calls, n_agents, arrival_rate, service_time, seed, target_wait):
    """Same work as the parallel versions, in one process with no pool: the true sequential reference."""
    total_calls = total_answered = 0
    total_wait = 0.0
    for child in SeedSequence(seed).spawn(n_replications):
        task = (int(child.generate_state(1)[0]), n_calls, arrival_rate, service_time, n_agents, target_wait)
        calls, answered, wait = _simulate_one(task)
        total_calls += calls
        total_answered += answered
        total_wait += wait
    return {"answered_within_target": total_answered, "average_wait_sec": total_wait / total_calls}


def check_same_result(reference, result, label):
    """Correctness guard: answered count must match exactly, average wait within 1e-9 (relative)."""
    ok = result["answered_within_target"] == reference["answered_within_target"]
    ok = ok and math.isclose(result["average_wait_sec"], reference["average_wait_sec"], rel_tol=1e-9)
    if not ok:
        print(f"WARNING: {label} differs from the sequential run: {result} vs {reference}")
    return ok


def version_kwargs(args, workers, n_rep):
    """Arguments for the chosen version, plus the chunk/batch size to write in the CSV."""
    kwargs = dict(
        n_replications=n_rep, n_calls=args.calls, n_agents=args.agents, arrival_rate=args.arrival_rate,
        service_time=args.service_time, workers=workers, seed=args.seed, target_wait=args.target_wait,
    )
    chunksize = batch_size = ""
    if args.version == "numpy":
        if args.batch_size is not None:
            kwargs["batch_size"] = args.batch_size
        batch_size = args.batch_size if args.batch_size is not None else 32  # default of run_numpy
    else:
        if args.chunksize is not None:
            kwargs["chunksize"] = args.chunksize
            chunksize = args.chunksize
        elif args.version == "pool":
            chunksize = max(1, n_rep // (workers * 4))  # default of run_parallel
    return kwargs, chunksize, batch_size


def benchmark(mode, args, run):
    rows = []
    references = {}  # sequential reference, computed once per problem size
    job_id = os.environ.get("SLURM_JOB_ID", "")
    node = socket.gethostname()

    for workers in sorted(set(args.workers)):
        n_rep = args.replications if mode == "strong" else args.replications_per_worker * workers
        kwargs, chunksize, batch_size = version_kwargs(args, workers, n_rep)

        if n_rep not in references:
            references[n_rep] = run_sequential(
                n_rep, args.calls, args.agents, args.arrival_rate, args.service_time, args.seed, args.target_wait)

        run(**kwargs)  # untimed warm-up, so imports and first process start-up do not distort repetition 1

        times = []
        for rep in range(1, args.reps + 1):
            load1 = os.getloadavg()[0]
            start = time.perf_counter()
            result = run(**kwargs)
            elapsed = time.perf_counter() - start
            check_same_result(references[n_rep], result, f"{args.version}, {workers} workers, rep {rep}")
            times.append(elapsed)
            rows.append({
                "version": args.version, "mode": mode, "workers": workers, "n_replications": n_rep,
                "n_calls_per_replication": args.calls, "chunksize": chunksize, "batch_size": batch_size,
                "repetition": rep, "seconds": round(elapsed, 6), "service_level": result["service_level"],
                "answered_within_target": result["answered_within_target"],
                "average_wait_sec": result["average_wait_sec"], "node": node, "slurm_job_id": job_id,
                "date": datetime.now().isoformat(timespec="seconds"), "load1": load1,
            })
            print(f"[{args.version} {mode}] workers={workers:>3} rep={rep}/{args.reps} time={elapsed:.3f}s")
        print(f"[{args.version} {mode}] workers={workers:>3} median={statistics.median(times):.3f}s")
    return rows


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Scaling benchmark for the call-centre simulation")
    parser.add_argument("--version", choices=list(VERSIONS), default="pool")
    parser.add_argument("--mode", choices=["strong", "weak", "both"], default="strong")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--replications", type=int, default=64, help="strong scaling: total replications")
    parser.add_argument("--replications-per-worker", type=int, default=8, help="weak scaling: replications per worker")
    parser.add_argument("--calls", type=int, default=20000, help="calls per replication")
    parser.add_argument("--reps", type=int, default=5, help="timed repetitions per worker count")
    parser.add_argument("--chunksize", type=int, default=None, help="pool/cython: replications per chunk")
    parser.add_argument("--batch-size", type=int, default=None, help="numpy: replications per batch")
    parser.add_argument("--agents", type=int, default=9)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--service-time", type=float, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-wait", type=float, default=30)
    parser.add_argument("--tag", default="", help="optional suffix for the output file, e.g. cluster")
    args = parser.parse_args()

    run = load_version(args.version)
    suffix = f"_{args.tag}" if args.tag else ""
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id:
        suffix += f"_{job_id}"

    for mode in (["strong", "weak"] if args.mode == "both" else [args.mode]):
        rows = benchmark(mode, args, run)
        save_csv(CSV_DIR / f"{mode}_{args.version}{suffix}.csv", rows)


if __name__ == "__main__":
    main()
