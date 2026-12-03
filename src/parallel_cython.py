"""Process-pool replications with the Cython kernel (src/sim_cython.pyx).

Same structure as src/parallel_pool.py: one task per replication, each worker
generates its own data from its seed and simulates it. Build the kernel first:

    python setup.py build_ext --inplace

backend="thread" runs the same tasks on a ThreadPoolExecutor using the
GIL-releasing kernel, to show Cython running real parallel threads.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from numpy.random import SeedSequence

from .data_gen import generate_arrival_times, generate_service_times

try:
    from .sim_cython import simulate, simulate_nogil
except ImportError as exc:  # pragma: no cover - depends on the build step
    raise ImportError(
        "Cython kernel not built. Run: python setup.py build_ext --inplace"
    ) from exc

# one replication run inside a worker
def _simulate_one(args):
    """Run one replication; returns (n_calls, answered, total_wait_sec)."""
    seed, n_calls, arrival_rate, service_time, n_agents, target_wait, release_gil = args
    arrivals = np.ascontiguousarray(
        generate_arrival_times(n_calls, arrival_rate, seed=seed) * 60, dtype=np.float64
    )
    services = np.ascontiguousarray(
        generate_service_times(n_calls, service_time, seed=seed + 1), dtype=np.float64
    )
    kernel = simulate_nogil if release_gil else simulate
    answered, total_wait = kernel(arrivals, services, n_agents, float(target_wait))
    return n_calls, answered, total_wait

# the main function
def run_cython(
    n_replications=20,
    n_calls=1000,
    n_agents=9,
    arrival_rate=2.0,
    service_time=180,
    workers=1,
    seed=42,
    target_wait=30,
    chunksize=None,
    backend="process",
):
    """Run replications with the Cython kernel on `workers` processes (or threads)."""
    if n_replications < 1 or n_calls < 1 or workers < 1:
        raise ValueError("Replications, calls and workers must be positive")
    if backend not in ("process", "thread"):
        raise ValueError("backend must be 'process' or 'thread'")
    if chunksize is None:
        chunksize = max(1, n_replications // (workers * 4))
    if chunksize < 1:
        raise ValueError("chunksize must be positive")

    release_gil = backend == "thread"
    child_seeds = SeedSequence(seed).spawn(n_replications)
    tasks = [
        (int(child.generate_state(1)[0]), n_calls, arrival_rate, service_time,
         n_agents, target_wait, release_gil)
        for child in child_seeds
    ]

    if backend == "process":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_simulate_one, tasks, chunksize=chunksize))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_simulate_one, tasks))

    total_calls = sum(r[0] for r in results)
    total_answered = sum(r[1] for r in results)
    total_wait = sum(r[2] for r in results)

    return {
        "workers": workers,
        "n_replications": n_replications,
        "n_calls": total_calls,
        "n_agents": n_agents,
        "answered_within_target": total_answered,
        "service_level": total_answered / total_calls,
        "average_wait_sec": total_wait / total_calls,
    }

# the command line that lets us run the main function
# ex: python -m src.parallel_cython --workers 4 --replications 20 --calls 1000 --agents 9 --seed 42
if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Cython call center simulation")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--agents", type=int, default=9)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--service-time", type=float, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-wait", type=float, default=30)
    parser.add_argument("--chunksize", type=int, default=None)
    parser.add_argument("--backend", choices=["process", "thread"], default="process")
    args = parser.parse_args()

    result = run_cython(
        n_replications=args.replications,
        n_calls=args.calls,
        n_agents=args.agents,
        arrival_rate=args.arrival_rate,
        service_time=args.service_time,
        workers=args.workers,
        seed=args.seed,
        target_wait=args.target_wait,
        chunksize=args.chunksize,
        backend=args.backend,
    )
    print(json.dumps(result, indent=2))