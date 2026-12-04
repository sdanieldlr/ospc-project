"""Staffing answer: fewest agents so that >= 80% of calls wait <= 30 s.

Uses the Cython version (src/parallel_cython.run_cython). Every agent count
gets the same seed, so all counts are simulated on the same calls. Erlang C
(src/metrics.py) is printed next to each result as a cross-check.

Run from the project root, after `python setup.py build_ext --inplace`:

    python runs/staffing.py --workers 4 --replications 64 --calls 20000 --seed 42
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

# Make "import src..." work when the file is run as `python runs/staffing.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import erlang_c_service_level  # noqa: E402
from src.parallel_cython import run_cython  # noqa: E402

CSV_PATH = ROOT / "results" / "csv" / "staffing.csv"


def erlang_or_none(arrival_rate, service_time, n_agents, target_wait):
    """Erlang C service level, or None when the queue is unstable (too few agents)."""
    try:
        return erlang_c_service_level(arrival_rate, service_time, n_agents, target_wait)
    except ValueError:
        return None


def find_staffing(args):
    """Try 1, 2, ... agents; stop at the first that meets the target service level."""
    rows = []
    for n_agents in range(1, args.max_agents + 1):
        result = run_cython(
            n_replications=args.replications,
            n_calls=args.calls,
            n_agents=n_agents,
            arrival_rate=args.arrival_rate,
            service_time=args.service_time,
            workers=args.workers,
            seed=args.seed,
            target_wait=args.target_wait,
        )
        erlang = erlang_or_none(args.arrival_rate, args.service_time, n_agents, args.target_wait)
        rows.append({
            "n_agents": n_agents,
            "service_level": result["service_level"],
            "answered_within_target": result["answered_within_target"],
            "average_wait_sec": result["average_wait_sec"],
            "erlang_c_service_level": erlang,
            "meets_target": result["service_level"] >= args.target_level,
        })
        if result["service_level"] >= args.target_level:
            return n_agents, rows
    return None, rows


def write_csv(args, rows):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    extra = {
        "n_replications": args.replications,
        "n_calls_per_replication": args.calls,
        "arrival_rate": args.arrival_rate,
        "service_time": args.service_time,
        "target_wait": args.target_wait,
        "target_level": args.target_level,
        "seed": args.seed,
        "workers": args.workers,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) + list(extra))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **extra})


def main():
    parser = argparse.ArgumentParser(description="Minimum agents for the service-level target")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replications", type=int, default=64)
    parser.add_argument("--calls", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--service-time", type=float, default=180)
    parser.add_argument("--target-wait", type=float, default=30)
    parser.add_argument("--target-level", type=float, default=0.80)
    parser.add_argument("--max-agents", type=int, default=50)
    args = parser.parse_args()

    best, rows = find_staffing(args)

    print(f"{'agents':>6}  {'sim SL':>8}  {'avg wait (s)':>12}  {'Erlang C SL':>11}")
    for r in rows:
        erlang = "unstable" if r["erlang_c_service_level"] is None else f"{r['erlang_c_service_level']:.4f}"
        print(f"{r['n_agents']:>6}  {r['service_level']:>8.4f}  {r['average_wait_sec']:>12.2f}  {erlang:>11}")

    write_csv(args, rows)
    print(f"\nSaved {CSV_PATH.relative_to(ROOT)}")
    if best is None:
        print(f"No agent count up to {args.max_agents} reaches {args.target_level:.0%}")
    else:
        print(f"Minimum agents: {best} "
              f"(>= {args.target_level:.0%} of calls answered within {args.target_wait:g} s)")


if __name__ == "__main__":
    main()
