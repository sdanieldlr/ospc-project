"""Compare simulated M/M/c service levels with the Erlang C formula."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

# Make "import src..." work when run as `python runs/erlang_validation.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from numpy.random import SeedSequence  # noqa: E402

from src.data_gen import generate_call_data  # noqa: E402
from src.metrics import erlang_c_service_level, find_minimum_agents_erlang_c  # noqa: E402
from src.sim_core import simulate_call_center  # noqa: E402


AGENT_COUNTS = range(7, 13)
T_95_DF_19 = 2.093024054  # two-sided 95% Student-t critical value, 19 df


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate simulated service levels against Erlang C."
    )
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--calls", type=int, default=200_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--service-time", type=float, default=180.0)
    parser.add_argument("--target-wait", type=float, default=30.0)
    parser.add_argument("--target-service-level", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("results/csv/erlang_validation.csv")
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="also (over)write report/sections/leyre.md with a generated draft",
    )
    args = parser.parse_args()

    if args.replications != 20:
        parser.error("the assigned validation uses exactly 20 replications (19 df for the 95% t interval)")
    if args.calls <= 0:
        parser.error("--calls must be positive")
    if args.warmup < 0 or args.warmup >= args.calls:
        parser.error("--warmup must be non-negative and smaller than --calls")
    if args.arrival_rate <= 0 or args.service_time <= 0 or args.target_wait < 0:
        parser.error("rates and service time must be positive; target wait non-negative")
    return args


def mean_and_ci(values):
    n = len(values)
    mean = sum(values) / n
    sample_variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    half_width = T_95_DF_19 * math.sqrt(sample_variance / n)
    return mean, max(0.0, mean - half_width), min(1.0, mean + half_width)


def simulate_service_level(n_agents, calls, warmup, seeds, arrival_rate=2.0,
                           service_time=180.0, target_wait=30.0):
    """Return one post-warm-up service level per seed (one per replication)."""
    levels = []
    for seed in seeds:
        data = generate_call_data(
            n_calls=calls,
            arrival_rate_per_minute=arrival_rate,
            mean_service_time_seconds=service_time,
            seed=seed,
        )
        _, records = simulate_call_center(
            data, n_agents=n_agents, target_wait_sec=target_wait
        )
        measured = records[warmup:]
        within = sum(r["answered_within_target"] for r in measured)
        levels.append(within / len(measured))
    return levels


def write_report(args, rows, output_csv):
    theoretical_min = find_minimum_agents_erlang_c(
        args.arrival_rate,
        args.service_time,
        args.target_service_level,
        args.target_wait,
        max_agents=max(AGENT_COUNTS),
    )
    table = [
        "| Agents | Simulated service level | 95% CI across replications | Erlang C | Inside CI? |",
        "|---:|---:|:---:|---:|:---:|",
    ]
    for row in rows:
        table.append(
            f"| {row['n_agents']} | {row['simulation_mean']:.5f} "
            f"| [{row['ci95_low']:.5f}, {row['ci95_high']:.5f}] "
            f"| {row['erlang_c_service_level']:.5f} "
            f"| {'yes' if row['erlang_c_inside_ci'] else 'no'} |"
        )

    empirical_min = next(
        (int(row["n_agents"]) for row in rows if float(row["simulation_mean"]) >= args.target_service_level),
        None,
    )
    report = f"""# Leyre — correctness and Erlang C validation

The Erlang C functions were tested against known reference values, the 80% staffing threshold, unstable queues, zero arrivals, and invalid inputs. Equivalence tests compare the process-pool and NumPy implementations with the sequential replication reference across worker counts and chunk/batch sizes. Run `python -m pytest -q` to execute the complete suite.

The analytical comparison uses the M/M/c assumptions: Poisson arrivals, exponential service, identical agents, and a steady-state queue. Each replication uses a child seed from `SeedSequence.spawn`; the first {args.warmup:,} of {args.calls:,} calls are discarded as warm-up. Results below aggregate {args.replications} independent replication-level service levels per staffing value. The 95% confidence intervals use the two-sided Student-t critical value for {args.replications - 1} degrees of freedom. The theoretical minimum staffing is {theoretical_min}; the first simulated mean meeting the {args.target_service_level:.0%} threshold is {empirical_min if empirical_min is not None else 'not reached in the tested range'}. Small differences are expected because the simulation is finite and the confidence interval reflects replication-to-replication sampling variation.

{chr(10).join(table)}

Validation data: `{output_csv.as_posix()}`. Parameters: arrival rate {args.arrival_rate:g} calls/minute, mean service {args.service_time:g} seconds, and wait target {args.target_wait:g} seconds.
"""
    Path("report/sections/leyre.md").write_text(report, encoding="utf-8")


def main():
    args = parse_args()
    child_seeds = SeedSequence(args.seed).spawn(args.replications)
    seeds = [int(child.generate_state(1)[0]) for child in child_seeds]
    summaries = []

    for n_agents in AGENT_COUNTS:
        replication_levels = simulate_service_level(
            n_agents, args.calls, args.warmup, seeds,
            args.arrival_rate, args.service_time, args.target_wait,
        )

        sim_mean, ci_low, ci_high = mean_and_ci(replication_levels)
        theoretical = erlang_c_service_level(
            args.arrival_rate, args.service_time, n_agents, args.target_wait
        )
        summaries.append(
            {
                "n_agents": n_agents,
                "replications": args.replications,
                "calls_per_replication": args.calls,
                "warmup_calls_discarded": args.warmup,
                "measured_calls_per_replication": args.calls - args.warmup,
                "simulation_mean": sim_mean,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "erlang_c_service_level": theoretical,
                "simulation_minus_erlang_c": sim_mean - theoretical,
                "erlang_c_inside_ci": ci_low <= theoretical <= ci_high,
                "arrival_rate_per_minute": args.arrival_rate,
                "mean_service_time_seconds": args.service_time,
                "target_wait_seconds": args.target_wait,
                "seed": args.seed,
            }
        )
        print(
            f"agents={n_agents:2d}  simulated={sim_mean:.5f} "
            f"95% CI=[{ci_low:.5f}, {ci_high:.5f}]  Erlang C={theoretical:.5f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Wrote validation CSV: {args.output}")
    if args.write_report:
        write_report(args, summaries, args.output)
        print("Wrote report section: report/sections/leyre.md")


if __name__ == "__main__":
    main()
