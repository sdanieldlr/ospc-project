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


POOL_PROBE_SLEEP = 0.05  # seconds each probe task sleeps, so every worker really starts (subtracted below)


def _probe(seconds):
    time.sleep(seconds)


def run_info():
    """Where and when a row was measured."""
    return {"node": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "date": datetime.now().isoformat(timespec="seconds"), "load1": os.getloadavg()[0]}


def overhead_pool(args):
    """Time the start-up and the shutdown of a process pool, with no simulation work.

    startup  = create the pool and get one probe task done by every worker (minus the probe sleep)
    shutdown = leave the `with` block (pool.shutdown(wait=True))
    """
    from concurrent.futures import ProcessPoolExecutor

    rows = []
    for workers in sorted(set(args.workers)):
        for rep in range(1, args.reps + 1):
            info = run_info()
            start = time.perf_counter()
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_probe, [POOL_PROBE_SLEEP] * workers))
                ready = time.perf_counter()
            end = time.perf_counter()
            startup = max(ready - start - POOL_PROBE_SLEEP, 0.0)
            rows.append({"workers": workers, "repetition": rep, "startup_seconds": round(startup, 6),
                         "shutdown_seconds": round(end - ready, 6), **info})
            print(f"[overhead pool] workers={workers:>3} rep={rep}/{args.reps} "
                  f"startup={startup:.3f}s shutdown={end - ready:.3f}s")
    return rows


def overhead_datagen(args):
    """Time the generation of the call data on its own (what each worker does before simulating).

    Times `--datagen-sample` replications and scales up, because generating all of them can take minutes.
    """
    from src.data_gen import generate_call_data

    sample = min(args.datagen_sample, args.replications)
    seeds = [int(c.generate_state(1)[0]) for c in SeedSequence(args.seed).spawn(sample)]
    rows = []
    for rep in range(1, args.reps + 1):
        info = run_info()
        start = time.perf_counter()
        for s in seeds:
            generate_call_data(args.calls, args.arrival_rate, args.service_time, seed=s)
        elapsed = time.perf_counter() - start
        per_rep = elapsed / sample
        rows.append({"n_calls_per_replication": args.calls, "sample_replications": sample, "repetition": rep,
                     "seconds": round(elapsed, 6), "seconds_per_replication": round(per_rep, 6),
                     "n_replications": args.replications,
                     "estimated_total_seconds": round(per_rep * args.replications, 3), **info})
        print(f"[overhead datagen] rep={rep}/{args.reps} {per_rep:.3f}s per replication "
              f"-> about {per_rep * args.replications:.1f}s for {args.replications} replications")
    return rows


def save_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Scaling benchmark for the call-centre simulation")
    parser.add_argument("--version", choices=list(VERSIONS), default="pool")
    parser.add_argument("--mode", choices=["strong", "weak", "both", "overhead"], default="strong",
                        help="overhead: time pool start-up/shutdown and data generation on their own")
    parser.add_argument("--datagen-sample", type=int, default=10,
                        help="overhead mode: replications whose data generation is timed (then scaled up)")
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

    suffix = f"_{args.tag}" if args.tag else ""
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id:
        suffix += f"_{job_id}"

    if args.mode == "overhead":
        pool_cols = ["workers", "repetition", "startup_seconds", "shutdown_seconds",
                     "node", "slurm_job_id", "date", "load1"]
        gen_cols = ["n_calls_per_replication", "sample_replications", "repetition", "seconds",
                    "seconds_per_replication", "n_replications", "estimated_total_seconds",
                    "node", "slurm_job_id", "date", "load1"]
        save_csv(CSV_DIR / f"overhead_pool{suffix}.csv", overhead_pool(args), pool_cols)
        save_csv(CSV_DIR / f"overhead_datagen{suffix}.csv", overhead_datagen(args), gen_cols)
        return

    run = load_version(args.version)

    for mode in (["strong", "weak"] if args.mode == "both" else [args.mode]):
        rows = benchmark(mode, args, run)
        save_csv(CSV_DIR / f"{mode}_{args.version}{suffix}.csv", rows)


if __name__ == "__main__":
    main()
