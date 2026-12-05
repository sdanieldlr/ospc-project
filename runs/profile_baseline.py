"""Profile the sequential baseline and estimate its parallel fraction.

Run from the project root:

    python runs/profile_baseline.py                                   # medium run, profiled
    python runs/profile_baseline.py --no-profile --replications 2400 --calls 300000   # full size, no profiler

The run does the same work as the sequential reference in runs/benchmark.py:
for each replication, generate the calls and simulate the queue.

Phases:
    serial   : spawning the seeds, adding up the results
    parallel : generating and simulating each replication (independent per replication)

Outputs (profiled run) in results/profiling/:
    profile_top_<tag>.txt     top functions by cumulative and own time (cProfile)
    phase_times_<tag>.csv     seconds per phase, measured WITHOUT the profiler
    profile_<tag>.prof        raw cProfile data (open with snakeviz or pstats)
"""

import argparse
import cProfile
import csv
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from numpy.random import SeedSequence  # noqa: E402

from src.data_gen import generate_call_data  # noqa: E402
from src.sim_core import simulate_call_center  # noqa: E402

OUT_DIR = ROOT / "results" / "profiling"


def run_baseline(n_replications, n_calls, n_agents, arrival_rate, service_time, seed, target_wait):
    """Sequential run, timing each phase. Same results as benchmark.run_sequential."""
    t = {"spawn_seeds": 0.0, "generate": 0.0, "simulate": 0.0, "sum_results": 0.0}

    start = time.perf_counter()
    seeds = [int(c.generate_state(1)[0]) for c in SeedSequence(seed).spawn(n_replications)]
    t["spawn_seeds"] = time.perf_counter() - start

    per_rep = []
    for s in seeds:
        start = time.perf_counter()
        calls = generate_call_data(n_calls, arrival_rate, service_time, seed=s)
        mid = time.perf_counter()
        summary, _ = simulate_call_center(calls, n_agents=n_agents, target_wait_sec=target_wait)
        end = time.perf_counter()
        t["generate"] += mid - start
        t["simulate"] += end - mid
        per_rep.append((summary["n_calls"], summary["answered_within_target"],
                        summary["average_wait_sec"] * summary["n_calls"]))

    start = time.perf_counter()
    total_calls = sum(r[0] for r in per_rep)
    answered = sum(r[1] for r in per_rep)
    wait = sum(r[2] for r in per_rep)
    t["sum_results"] = time.perf_counter() - start

    result = {
        "n_replications": n_replications,
        "n_calls": total_calls,
        "n_agents": n_agents,
        "answered_within_target": answered,
        "service_level": answered / total_calls,
        "average_wait_sec": wait / total_calls,
    }
    return result, t


def write_phase_csv(path, phases):
    total = sum(phases.values())
    parallel = phases["generate"] + phases["simulate"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "kind", "seconds", "fraction"])
        for name, sec in phases.items():
            kind = "parallel" if name in ("generate", "simulate") else "serial"
            w.writerow([name, kind, f"{sec:.6f}", f"{sec / total:.8f}"])
        w.writerow(["total", "", f"{total:.6f}", "1"])
    return parallel / total


def main():
    p = argparse.ArgumentParser(description="Profile the sequential baseline")
    p.add_argument("--replications", type=int, default=40)
    p.add_argument("--calls", type=int, default=100000)
    p.add_argument("--agents", type=int, default=9)
    p.add_argument("--arrival-rate", type=float, default=2.0)
    p.add_argument("--service-time", type=float, default=180)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-wait", type=float, default=30)
    p.add_argument("--top", type=int, default=25, help="number of functions to keep in the report")
    p.add_argument("--no-profile", action="store_true",
                   help="just run and time the baseline (used by jobs/characterize.sbatch)")
    p.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"))
    a = p.parse_args()

    args = (a.replications, a.calls, a.agents, a.arrival_rate, a.service_time, a.seed, a.target_wait)

    # 1. Plain run: phase times without profiler overhead.
    start = time.perf_counter()
    result, phases = run_baseline(*args)
    elapsed = time.perf_counter() - start
    print(json.dumps({**result, "elapsed_sec": round(elapsed, 3)}, indent=2))

    if a.no_profile:
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frac = write_phase_csv(OUT_DIR / f"phase_times_{a.tag}.csv", phases)

    # 2. Profiled run: which functions take the time.
    prof = cProfile.Profile()
    prof.enable()
    run_baseline(*args)
    prof.disable()
    prof.dump_stats(OUT_DIR / f"profile_{a.tag}.prof")

    buf = io.StringIO()
    buf.write(f"Sequential baseline: {a.replications} replications x {a.calls} calls, "
              f"{a.agents} agents, seed {a.seed}\n\n")
    stats = pstats.Stats(prof, stream=buf).strip_dirs()
    buf.write("=== Top functions by cumulative time ===\n")
    stats.sort_stats("cumulative").print_stats(a.top)
    buf.write("=== Top functions by own (tottime) time ===\n")
    stats.sort_stats("tottime").print_stats(a.top)
    (OUT_DIR / f"profile_top_{a.tag}.txt").write_text(buf.getvalue())

    # 3. Summary: parallel fraction and Amdahl's limit.
    print("\nPhase times (no profiler):")
    for name, sec in phases.items():
        print(f"  {name:<12} {sec:10.4f} s")
    print(f"\nParallel fraction p = {frac:.6f}  (serial = {1 - frac:.2e})")
    for n in (2, 8, 32, 64):
        print(f"  Amdahl max speedup with {n:>2} workers: {1 / ((1 - frac) + frac / n):.2f}x")
    print(f"\nSaved to {OUT_DIR}/ (tag {a.tag})")


if __name__ == "__main__":
    main()
