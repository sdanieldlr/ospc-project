import os
from time import perf_counter_ns, process_time_ns
from concurrent.futures import ProcessPoolExecutor
from numpy.random import SeedSequence
from .data_gen import generate_call_data
from .sim_core import simulate_call_center


def _simulate_one(args):
    """Run one independent call-center simulation."""
    seed, n_calls, arrival_rate, service_time, n_agents, target_wait = args

    calls = generate_call_data(
        n_calls=n_calls,
        arrival_rate_per_minute=arrival_rate,
        mean_service_time_seconds=service_time,
        seed=seed,
    )

    summary, _ = simulate_call_center(
        calls,
        n_agents=n_agents,
        target_wait_sec=target_wait,
    )

    return (
        summary["n_calls"],
        summary["answered_within_target"],
        summary["average_wait_sec"] * summary["n_calls"],
    )


def _simulate_one_diagnostic(args):
    """Record worker identity, wall time and CPU time."""
    pid = os.getpid()
    start = perf_counter_ns()
    cpu_start = process_time_ns()

    result = _simulate_one(args)

    cpu_elapsed = process_time_ns() - cpu_start
    end = perf_counter_ns()

    return result, pid, start, end, cpu_elapsed


def _summarize_diagnostics(records, workers, chunksize):
    """Measure workload distribution across process workers."""
    stats = {}

    for _, pid, start, end, cpu_time in records:
        worker = stats.setdefault(pid, {
            "replications": 0,
            "active_ns": 0,
            "cpu_ns": 0,
            "first_start": start,
            "last_end": end,
        })
        worker["replications"] += 1
        worker["active_ns"] += end - start
        worker["cpu_ns"] += cpu_time
        worker["first_start"] = min(worker["first_start"], start)
        worker["last_end"] = max(worker["last_end"], end)

    first_start = min(w["first_start"] for w in stats.values())
    last_end = max(w["last_end"] for w in stats.values())
    span = last_end - first_start

    mean_replications = len(records) / workers
    max_replications = max(
        w["replications"] for w in stats.values()
    )

    return {
        "requested_workers": workers,
        "workers_with_tasks": len(stats),
        "workers_without_tasks": workers - len(stats),
        "chunksize": chunksize,
        "total_replications": len(records),
        "total_chunks": (len(records) + chunksize - 1) // chunksize,
        "mean_replications_per_worker": mean_replications,
        "replication_imbalance_ratio": (
            max_replications / mean_replications
        ),
        "execution_span_seconds": span / 1e9,
        "replication_active_fraction": (
            sum(w["active_ns"] for w in stats.values())
            / (workers * span) if span else 0.0
        ),
        "worker_statistics": [
            {
                "pid": pid,
                "replications": w["replications"],
                "computation_wall_seconds": w["active_ns"] / 1e9,
                "computation_cpu_seconds": w["cpu_ns"] / 1e9,
                "completion_gap_seconds": (
                    last_end - w["last_end"]
                ) / 1e9,
            }
            for pid, w in sorted(stats.items())
        ],
    }


def run_parallel(
    n_replications=20,
    n_calls=1000,
    n_agents=9,
    arrival_rate=2.0,
    service_time=180,
    workers=1,
    seed=42,
    target_wait=30,
    chunksize=None,
    diagnostics=None,
):
    """Run identical simulation work with different worker counts."""

    if n_replications < 1 or n_calls < 1 or workers < 1:
        raise ValueError("Replications, calls and workers must be positive")

    if chunksize is None:
        chunksize = max(1, n_replications // (workers * 4))
    elif isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize < 1:
        raise ValueError("chunksize must be a positive integer")

    # Seeds are independent of how many workers we use.
    child_seeds = SeedSequence(seed).spawn(n_replications)

    tasks = [
        (
            int(child.generate_state(1)[0]),
            n_calls,
            arrival_rate,
            service_time,
            n_agents,
            target_wait,
        )
        for child in child_seeds
    ]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        if diagnostics is None:
            results = list(pool.map(
                _simulate_one, tasks,
                chunksize=chunksize,
            ))
        else:
            records = list(pool.map(
                _simulate_one_diagnostic, tasks,
                chunksize=chunksize,
            ))
            results = [record[0] for record in records]
            diagnostics.update(
                _summarize_diagnostics(records, workers, chunksize)
            )

    total_calls = sum(result[0] for result in results)
    total_answered = sum(result[1] for result in results)
    total_wait = sum(result[2] for result in results)

    return {
        "workers": workers,
        "n_replications": n_replications,
        "n_calls": total_calls,
        "n_agents": n_agents,
        "answered_within_target": total_answered,
        "service_level": total_answered / total_calls,
        "average_wait_sec": total_wait / total_calls,
    }
if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Parallel call center simulation"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--agents", type=int, default=9)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--service-time", type=float, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-wait", type=float, default=30)

    parser.add_argument("--chunksize", type=int, default=None,
                        help="Replications per process-pool chunk")

    parser.add_argument(
        "--diagnostics",
        default=None,
        metavar="PATH",
        help="Export worker-level diagnostics to JSON",
    )

    args = parser.parse_args()
    diagnostics = {} if args.diagnostics else None

    result = run_parallel(
        n_replications=args.replications,
        n_calls=args.calls,
        n_agents=args.agents,
        arrival_rate=args.arrival_rate,
        service_time=args.service_time,
        workers=args.workers,
        seed=args.seed,
        target_wait=args.target_wait,
        chunksize=args.chunksize,
        diagnostics=diagnostics,
    )

    if diagnostics is not None:
        from pathlib import Path

        output = Path(args.diagnostics)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(diagnostics, indent=2))

    print(json.dumps(result, indent=2))