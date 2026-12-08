#!/usr/bin/env python3
"""Build benchmark figures and summary tables from results/csv/*.csv.
Run from the repository root:
    python analysis/make_figures.py

The script accepts both the current benchmark schema and the legacy
strong_raw_cluster.csv / weak_raw_cluster.csv files (which were produced by
the old run_scaling.sbatch and therefore represent process-pool runs).
Missing experiments are reported and skipped; no synthetic measurements are
created.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "results" / "csv"
PLOT_DIR = ROOT / "results" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

STYLE = {
    "pool": {"color": "#3569a8", "marker": "o", "label": "Process pool"},
    "pool_nadia_41989": {"color": "#d17a22", "marker": "D", "label": "Process pool (job 41989, Julia)"},
    "numpy": {"color": "#7a5195", "marker": "s", "label": "NumPy"},
    "cython": {"color": "#39845a", "marker": "^", "label": "Cython"},
}


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value)) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = math.nan) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def infer_version(path: Path, row: dict[str, str]) -> str:
    version = (row.get("version") or "").strip().lower()
    if version in STYLE:
        return version
    stem = path.stem.lower()
    for candidate in STYLE:
        if candidate in stem.split("_"):
            return candidate
    # The legacy run_scaling.sbatch called benchmark.py without --version;
    # benchmark.py's default is pool. Its outputs are named *_raw_cluster.csv.
    if stem in {"strong_raw_cluster", "weak_raw_cluster"}:
        return "pool"
    return "unknown"


def load_timing_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return primary scaling rows and parameter-sweep rows."""
    primary: list[dict[str, Any]] = []
    sweeps: list[dict[str, Any]] = []
    if not CSV_DIR.exists():
        print(f"ERROR: CSV directory not found: {CSV_DIR}")
        return primary, sweeps

    for path in sorted(CSV_DIR.glob("*.csv")):
        stem = path.stem.lower()
        # Exclude smoke tests and small validation runs.
        if "smoke" in stem or "validation" in stem:
            continue
        if "summary" in stem or stem.startswith(("erlang_validation", "overhead_")):
            continue
        try:
            rows = read_csv(path)
        except (OSError, UnicodeError, csv.Error) as exc:
            print(f"WARN: could not read {path.name}: {exc}")
            continue
        if not rows:
            continue

        # Files named strong_numpy_batch_sweep_<job>.csv are parameter sweeps too.
        # Keep them out of the main scaling curves; plot them separately below.
        is_sweep_file = "chunk_sweep" in stem or "batch_sweep" in stem
        for original in rows:
            row: dict[str, Any] = dict(original)
            mode = (row.get("mode") or "").strip().lower()
            if mode not in {"strong", "weak"}:
                if stem.startswith("strong_"):
                    mode = "strong"
                elif stem.startswith("weak_"):
                    mode = "weak"
                else:
                    continue
            version = infer_version(path, original)
            # Keep Nadia's cluster experiment separate.
            if path.stem.lower().endswith("_41989"):
                version = "pool_nadia_41989"
            seconds = as_float(row.get("seconds"))
            workers = as_int(row.get("workers"))
            if version == "unknown" or not math.isfinite(seconds) or seconds <= 0 or workers < 1:
                continue
            row.update({
                "_source": path.name,
                "version": version,
                "mode": mode,
                "workers": workers,
                "seconds": seconds,
                "n_replications": as_int(row.get("n_replications")),
                "n_calls_per_replication": as_int(row.get("n_calls_per_replication")),
                "chunksize": as_int(row.get("chunksize"), -1),
                "batch_size": as_int(row.get("batch_size"), -1),
                "node": (row.get("node") or "").strip() or "legacy/unrecorded",
            })
            (sweeps if is_sweep_file else primary).append(row)
    return primary, sweeps


def config_key(row: dict[str, Any], mode: str) -> tuple[Any, ...]:
    """Comparable workload key; weak scaling fixes replications per worker."""
    replications = row["n_replications"]
    workload_size = replications if mode == "strong" else replications / row["workers"]
    return (
        row["version"], mode, workload_size,
        row["n_calls_per_replication"], row["batch_size"], row["node"],
        str(row.get("slurm_job_id") or "unrecorded"),
    )


def summarize(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    meta: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if row["mode"] != mode:
            continue
        key = (*config_key(row, mode), row["workers"])
        groups[key].append(row["seconds"])
        meta[key] = row

    out: list[dict[str, Any]] = []
    for key, times in sorted(groups.items(), key=lambda item: (str(item[0][0]), item[0][-1])):
        version, _, workload_size, calls, batch_size, node, job_id, workers = key
        out.append({
            "version": version,
            "mode": mode,
            "workers": workers,
            "replications_or_per_worker": workload_size,
            "n_calls_per_replication": calls,
            "batch_size": "" if batch_size == -1 else batch_size,
            "node": node,
            "slurm_job_id": job_id,
            "median_s": statistics.median(times),
            "min_s": min(times),
            "max_s": max(times),
            "stdev_s": statistics.stdev(times) if len(times) > 1 else 0.0,
            "count": len(times),
            "speedup": math.nan,
            "efficiency": math.nan,
        })

    # Calculate metrics within each comparable version/workload configuration.
    series: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in out:
        series[(row["version"], row["replications_or_per_worker"],
                row["n_calls_per_replication"], row["batch_size"], row["node"], row["slurm_job_id"])].append(row)
    for points in series.values():
        baseline = next((p for p in points if p["workers"] == 1), None)
        if baseline is None:
            continue
        t1 = baseline["median_s"]
        for point in points:
            if mode == "strong":
                speedup = t1 / point["median_s"]
            else:
                # Weak scaling: total work grows in proportion to workers.
                speedup = point["workers"] * t1 / point["median_s"]
            point["speedup"] = speedup
            point["efficiency"] = speedup / point["workers"]
    return out


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"table: {path.relative_to(ROOT)}")


def series_groups(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["version"], row["replications_or_per_worker"],
               row["n_calls_per_replication"], row["batch_size"], row.get("node", "legacy/unrecorded"), row["slurm_job_id"])
        groups[key].append(row)
    for points in groups.values():
        points.sort(key=lambda point: point["workers"])
    return groups


def series_label(key: tuple[Any, ...]) -> str:
    version, replications, calls, batch, node, job_id = key
    label = STYLE.get(version, {}).get("label", version)
    details = [f"rep={replications:g}", f"calls={calls:,}"]
    if batch not in ("", -1, None):
        details.append(f"batch={batch}")
    # Batch-size experiments were run on different nodes, so make that visible.
    if version == "numpy" and node != "legacy/unrecorded":
        details.append(f"node={node}")
    if job_id != "unrecorded" and version == "numpy":
        details.append(f"job={job_id}")
    return f"{label} (" + ", ".join(details) + ")"


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    output = PLOT_DIR / name
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"plot: {output.relative_to(ROOT)}")


def plot_scaling(summaries: list[dict[str, Any]], mode: str) -> None:
    groups = series_groups(summaries)
    if not groups:
        print(f"No {mode} scaling observations found; skipping plot.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, points in groups.items():
        version = key[0]
        style = STYLE.get(version, {})
        workers = [p["workers"] for p in points]
        medians = [p["median_s"] for p in points]
        lower = [m - p["min_s"] for m, p in zip(medians, points)]
        upper = [p["max_s"] - m for m, p in zip(medians, points)]
        ax.errorbar(workers, medians, yerr=[lower, upper],
                    marker=style.get("marker", "o"), color=style.get("color"),
                    capsize=4, linewidth=1.8, label=series_label(key))
    ax.set_xlabel("Workers")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylabel("Median runtime (seconds, log scale)")
    ax.set_title(f"{mode.title()} scaling: median runtime (min–max bars)")
    worker_ticks = sorted({p["workers"] for p in summaries})
    ax.set_xticks(worker_ticks, labels=[str(value) for value in worker_ticks])
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, f"{mode}_scaling_all_versions.png")


def plot_speedup_efficiency(summaries: list[dict[str, Any]], mode: str) -> None:
    groups = series_groups(summaries)
    valid = {key: [p for p in points if math.isfinite(p["speedup"])]
             for key, points in groups.items()}
    valid = {key: points for key, points in valid.items() if points}
    if not valid:
        print(f"No {mode} speedup baseline available; skipping speedup/efficiency plot.")
        return
    fig, (ax_speed, ax_eff) = plt.subplots(1, 2, figsize=(12, 4.8))
    for key, points in valid.items():
        style = STYLE.get(key[0], {})
        workers = [p["workers"] for p in points]
        speeds = [p["speedup"] for p in points]
        efficiencies = [p["efficiency"] for p in points]
        label = series_label(key)
        kwargs = {"marker": style.get("marker", "o"), "color": style.get("color"),
                  "linewidth": 1.8, "label": label}
        ax_speed.plot(workers, speeds, **kwargs)
        ax_eff.plot(workers, efficiencies, **kwargs)
    worker_ticks = sorted({p["workers"] for points in valid.values() for p in points})
    ax_speed.plot(worker_ticks, worker_ticks, "k--", alpha=0.5, label="Ideal")
    ax_eff.axhline(1.0, color="k", linestyle="--", alpha=0.5, label="Ideal")
    ax_speed.set(title=f"{mode.title()} scaling: speedup vs 1 worker", xlabel="Workers", ylabel="Speedup")
    ax_eff.set(title=f"{mode.title()} scaling: efficiency", xlabel="Workers", ylabel="Efficiency")
    for ax in (ax_speed, ax_eff):
        ax.set_xscale("log", base=2)
        ax.set_xticks(worker_ticks, labels=[str(value) for value in worker_ticks])
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)
    save_figure(fig, f"{mode}_speedup_efficiency.png")


def fit_amdahl(workers: list[int], speedups: list[float]) -> tuple[float, float]:
    """Fit S(p)=1/(f+(1-f)/p) by minimizing squared error over all points."""
    points = [(p, s) for p, s in zip(workers, speedups)
              if p >= 1 and math.isfinite(s) and s > 0]
    if len(points) < 2:
        raise ValueError("At least two valid scaling points are required for an Amdahl fit")

    def objective(serial_fraction: float) -> float:
        return sum((measured - 1.0 / (serial_fraction + (1.0 - serial_fraction) / p)) ** 2
                   for p, measured in points)

    # Golden-section search gives a continuous, high-resolution least-squares fit.
    left, right = 0.0, 1.0
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1, f2 = objective(x1), objective(x2)
    for _ in range(120):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = objective(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = objective(x2)
    estimate = (left + right) / 2.0
    rmse = math.sqrt(objective(estimate) / len(points))
    return estimate, rmse


def plot_amdahl(summaries: list[dict[str, Any]]) -> None:
    groups = series_groups(summaries)
    fit_rows: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for key, points in groups.items():
        points = [p for p in points if math.isfinite(p["speedup"])]
        # Amdahl's model predicts speedup >= 1. Skip NumPy series that slow down
        # as workers increase, and partial series with too few points to fit robustly.
        if len(points) < 3:
            print(f"Amdahl fit skipped for {series_label(key)}: fewer than three worker counts.")
            continue
        workers = [p["workers"] for p in points]
        speedups = [p["speedup"] for p in points]
        if any(value < 1.0 - 1e-8 for value in speedups):
            print(f"Amdahl fit skipped for {series_label(key)}: observed slowdown is outside the basic Amdahl model.")
            continue
        serial, rmse = fit_amdahl(workers, speedups)
        max_workers = max(workers)
        dense_workers = np.geomspace(1, max_workers, 300)
        curve = [1.0 / (serial + (1.0 - serial) / p) for p in dense_workers]
        style = STYLE.get(key[0], {})
        label = series_label(key)
        ax.scatter(workers, speedups, color=style.get("color"), marker=style.get("marker", "o"),
                   label=f"{style.get('label', key[0])}: measured")
        ax.plot(dense_workers, curve, color=style.get("color"), alpha=0.8, linewidth=1.8,
                label=f"{style.get('label', key[0])}: fit f={serial:.4f}")
        fit_rows.append({"version": key[0], "replications": key[1], "calls_per_replication": key[2],
                         "batch_size": key[3], "node": key[4], "slurm_job_id": key[5], "points_used": len(points),
                         "serial_fraction": serial, "amdahl_max_speedup": 1.0 / serial if serial > 0 else math.inf,
                         "rmse": rmse})
        plotted = True
    if not plotted:
        plt.close(fig)
        print("No complete strong-scaling series met the Amdahl-fit checks; skipping.")
        return
    max_workers = max(max(p["workers"] for p in points) for points in groups.values())
    ideal_workers = np.geomspace(1, max_workers, 300)
    ax.plot(ideal_workers, ideal_workers, "k--", alpha=0.35, label="Ideal")
    ax.set(title="Amdahl's law: least-squares fits using every point in each eligible series",
           xlabel="Workers", ylabel="Speedup")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({p["workers"] for points in groups.values() for p in points}),
                   labels=[str(value) for value in sorted({p["workers"] for points in groups.values() for p in points})])
    ax.set_xlim(left=1)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, "amdahl_fit_all_points.png")
    write_rows(CSV_DIR / "amdahl_fit_summary.csv", fit_rows)


def plot_derived_parallel_overhead(summaries: list[dict[str, Any]]) -> None:
    groups = series_groups(summaries)
    rows_out: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for key, points in groups.items():
        baseline = next((p["median_s"] for p in points if p["workers"] == 1), None)
        if baseline is None:
            continue
        style = STYLE.get(key[0], {})
        xs, ys = [], []
        for point in points:
            if point["workers"] == 1:
                continue
            overhead = point["median_s"] - baseline / point["workers"]
            xs.append(point["workers"])
            ys.append(overhead)
            rows_out.append({"version": key[0], "workers": point["workers"],
                             "replications": key[1], "calls_per_replication": key[2],
                             "batch_size": key[3], "node": key[4], "slurm_job_id": key[5],
                             "parallel_overhead_seconds": overhead})
        if xs:
            ax.plot(xs, ys, marker=style.get("marker", "o"), color=style.get("color"),
                    label=series_label(key))
            plotted = True
    if plotted:
        worker_ticks = sorted({point["workers"] for points in groups.values()
                                for point in points if point["workers"] > 1})
        ax.set_xscale("log", base=2)
        ax.set_xticks(worker_ticks, labels=[str(value) for value in worker_ticks])
        ax.axhline(0.0, color="grey", linestyle=":", alpha=0.6)
        ax.set(title="Derived strong-scaling overhead: T(p) − T(1)/p",
               xlabel="Workers", ylabel="Overhead (seconds)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        save_figure(fig, "parallel_overhead_derived.png")
        write_rows(CSV_DIR / "parallel_overhead_derived.csv", rows_out)
    else:
        plt.close(fig)
        print("No comparable strong-scaling baseline for derived overhead.")


def load_overhead_files() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    pool_rows: list[dict[str, str]] = []
    data_rows: list[dict[str, str]] = []
    for path in sorted(CSV_DIR.glob("overhead_*.csv")):
        if "summary" in path.stem.lower():
            continue
        rows = read_csv(path)
        if "pool" in path.stem:
            pool_rows.extend(rows)
        elif "datagen" in path.stem:
            data_rows.extend(rows)
    return pool_rows, data_rows


def plot_measured_overhead() -> None:
    pool_rows, data_rows = load_overhead_files()
    if pool_rows:
        groups: dict[int, list[dict[str, str]]] = defaultdict(list)
        for row in pool_rows:
            groups[as_int(row.get("workers"))].append(row)
        summary = []
        fig, ax = plt.subplots(figsize=(8, 5))
        xs = sorted(groups)
        for field, label, marker in (("startup_seconds", "Pool startup", "o"),
                                     ("shutdown_seconds", "Pool shutdown", "s")):
            medians = [statistics.median(as_float(r.get(field), 0.0) for r in groups[x]) for x in xs]
            lows = [min(as_float(r.get(field), 0.0) for r in groups[x]) for x in xs]
            highs = [max(as_float(r.get(field), 0.0) for r in groups[x]) for x in xs]
            ax.errorbar(xs, medians, yerr=[[m-l for m,l in zip(medians,lows)],
                                           [h-m for m,h in zip(medians,highs)]],
                        marker=marker, capsize=3, label=label)
            for x, med, low, high in zip(xs, medians, lows, highs):
                summary.append({"workers": x, "component": label,
                                "median_seconds": med, "min_seconds": low, "max_seconds": high})
        ax.set(title="Measured process-pool startup and shutdown overhead",
               xlabel="Workers", ylabel="Time (seconds)")
        ax.grid(True, alpha=0.25)
        ax.legend()
        save_figure(fig, "overhead_pool_startup_shutdown.png")
        write_rows(CSV_DIR / "overhead_pool_summary.csv", summary)
    else:
        print("No overhead_pool_*.csv found; measured startup/shutdown plot skipped.")

    if data_rows:
        valid = [r for r in data_rows if math.isfinite(as_float(r.get("seconds_per_replication")))]
        if valid:
            groups: dict[tuple[int, int], list[float]] = defaultdict(list)
            for row in valid:
                groups[(as_int(row.get("n_calls_per_replication")),
                        as_int(row.get("n_replications")))].append(as_float(row.get("seconds_per_replication")))
            out = []
            for (calls, reps), values in sorted(groups.items()):
                out.append({"n_calls_per_replication": calls, "n_replications": reps,
                            "median_seconds_per_replication": statistics.median(values),
                            "min_seconds_per_replication": min(values),
                            "max_seconds_per_replication": max(values)})
            fig, ax = plt.subplots(figsize=(7, 4.5))
            labels = [f"{r['n_calls_per_replication']:,} calls\n{r['n_replications']:,} reps" for r in out]
            med = [r["median_seconds_per_replication"] for r in out]
            low = [m-r["min_seconds_per_replication"] for m,r in zip(med,out)]
            high = [r["max_seconds_per_replication"]-m for m,r in zip(med,out)]
            ax.errorbar(range(len(out)), med, yerr=[low, high], fmt="o", capsize=4)
            ax.set_xticks(range(len(out)), labels)
            ax.set(title="Measured data-generation cost", ylabel="Seconds per replication")
            ax.grid(True, axis="y", alpha=0.25)
            save_figure(fig, "overhead_data_generation.png")
            write_rows(CSV_DIR / "overhead_datagen_summary.csv", out)
    else:
        print("No overhead_datagen_*.csv found; data-generation overhead plot skipped.")


def plot_parameter_sweeps(primary: list[dict[str, Any]], sweep_rows: list[dict[str, Any]]) -> None:
    chunk_rows = [r for r in sweep_rows if r.get("chunksize", -1) > 0]
    if chunk_rows:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in chunk_rows:
            key = (row["version"], row["workers"], row["n_replications"], row["n_calls_per_replication"])
            groups[key].append(row)
        summary = []
        fig, ax = plt.subplots(figsize=(8, 5))
        plotted = False
        for key, rows in groups.items():
            by_chunk: dict[int, list[float]] = defaultdict(list)
            for row in rows:
                by_chunk[row["chunksize"]].append(row["seconds"])
            if len(by_chunk) < 2:
                continue
            chunks = sorted(by_chunk)
            positions = list(range(len(chunks)))
            med = [statistics.median(by_chunk[c]) for c in chunks]
            lo = [min(by_chunk[c]) for c in chunks]
            hi = [max(by_chunk[c]) for c in chunks]
            ax.errorbar(positions, med, yerr=[[m-l for m,l in zip(med,lo)],
                                               [h-m for h,m in zip(hi,med)]],
                        marker="o", capsize=4,
                        label=f"{key[0]}, workers={key[1]}, reps={key[2]}, calls={key[3]:,}")
            for c, m, l, h in zip(chunks, med, lo, hi):
                summary.append({"version": key[0], "workers": key[1], "n_replications": key[2],
                                "n_calls_per_replication": key[3], "chunksize": c,
                                "median_s": m, "min_s": l, "max_s": h, "count": len(by_chunk[c])})
            plotted = True
        if plotted:
            ax.set(title="Chunk-size sweep (median runtime with min–max bars)",
                   xlabel="Chunk size (tested setting)", ylabel="Median runtime (seconds)")
            ax.set_xticks(positions, labels=[str(value) for value in chunks])
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
            save_figure(fig, "chunk_size_sweep.png")
            write_rows(CSV_DIR / "chunk_size_sweep_summary.csv", summary)
        else:
            plt.close(fig)
            print("Chunk sweep CSV found, but no configuration has two or more chunk sizes.")
    else:
        print("No chunk_sweep_*.csv found; chunk-size plot skipped.")

    numpy_rows = [r for r in primary + sweep_rows
                  if r["version"] == "numpy" and r["batch_size"] > 0]
    batch_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in numpy_rows:
        key = (row["workers"], row["n_replications"], row["n_calls_per_replication"])
        batch_groups[key].append(row)
    batch_summary = []
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for key, rows in batch_groups.items():
        by_batch: dict[int, list[float]] = defaultdict(list)
        for row in rows:
            by_batch[row["batch_size"]].append(row["seconds"])
        if len(by_batch) < 2:
            continue
        batches = sorted(by_batch)
        med = [statistics.median(by_batch[b]) for b in batches]
        lo = [min(by_batch[b]) for b in batches]
        hi = [max(by_batch[b]) for b in batches]
        ax.errorbar(batches, med, yerr=[[m-l for m,l in zip(med,lo)],
                                        [h-m for h,m in zip(hi,med)]],
                    marker="s", capsize=4,
                    label=f"{key[0]} workers")
        for b, m, l, h in zip(batches, med, lo, hi):
            batch_summary.append({"workers": key[0], "n_replications": key[1],
                                  "n_calls_per_replication": key[2], "batch_size": b,
                                  "median_s": m, "min_s": l, "max_s": h, "count": len(by_batch[b])})
        plotted = True
    if plotted:
        node_map: dict[int, set[str]] = defaultdict(set)
        for row in numpy_rows:
            if row["batch_size"] > 0 and row["n_calls_per_replication"] == 30000:
                node_map[row["batch_size"]].add(row.get("node", "unrecorded"))
        node_note = "; ".join(
            f"{batch}: {', '.join(sorted(nodes))}" for batch, nodes in sorted(node_map.items())
        )
        ax.set(title="NumPy batch-size sweep (exploratory, cross-node)",
               xlabel="Batch size", ylabel="Median runtime (seconds)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 32, 128, 512], labels=["8", "32", "128", "512"])
        ax.text(0.01, -0.22, f"Nodes by batch size: {node_note}. Cross-node results are exploratory, not a controlled comparison.",
                transform=ax.transAxes, fontsize=8, va="top", wrap=True)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        save_figure(fig, "batch_size_sweep.png")
        write_rows(CSV_DIR / "batch_size_sweep_summary.csv", batch_summary)
    else:
        plt.close(fig)
        print("No comparable multi-value batch-size sweep found; batch-size plot skipped.")


def plot_erlang_validation() -> None:
    path = CSV_DIR / "erlang_validation.csv"
    if not path.exists():
        print("No erlang_validation.csv found; analytical validation plot skipped.")
        return
    rows = read_csv(path)
    rows = [r for r in rows if all(math.isfinite(as_float(r.get(k)))
                                  for k in ("n_agents", "simulation_mean", "ci95_low", "ci95_high",
                                            "erlang_c_service_level"))]
    if not rows:
        print("erlang_validation.csv has no usable rows; skipping.")
        return
    rows.sort(key=lambda r: as_int(r["n_agents"]))
    agents = [as_int(r["n_agents"]) for r in rows]
    simulation = [as_float(r["simulation_mean"]) for r in rows]
    lower = [as_float(r["ci95_low"]) for r in rows]
    upper = [as_float(r["ci95_high"]) for r in rows]
    theoretical = [as_float(r["erlang_c_service_level"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(agents, simulation,
                yerr=[[m-l for m,l in zip(simulation,lower)],
                      [h-m for h,m in zip(upper,simulation)]],
                fmt="o", markersize=4, capsize=4, zorder=3,
                label="Simulation mean (95% CI)")
    ax.plot(agents, theoretical, "s--", markerfacecolor="none", markersize=7,
            zorder=2, label="Erlang C theoretical")
    ax.axhline(0.8, color="grey", linestyle=":", label="80% target")
    ax.set(title="Erlang C analytical validation", xlabel="Number of agents",
           ylabel="Calls answered within 30 seconds", ylim=(0, 1.02))
    ax.grid(True, alpha=0.25)
    ax.legend()
    save_figure(fig, "erlang_c_validation.png")




def plot_staffing() -> None:
    path = CSV_DIR / "staffing.csv"
    if not path.exists():
        print("No staffing.csv found; staffing plot skipped.")
        return
    rows = read_csv(path)
    rows = [r for r in rows if math.isfinite(as_float(r.get("service_level")))
            and as_int(r.get("n_agents")) > 0]
    if not rows:
        print("staffing.csv has no usable rows; staffing plot skipped.")
        return
    rows.sort(key=lambda r: as_int(r["n_agents"]))
    agents = [as_int(r["n_agents"]) for r in rows]
    simulated = [as_float(r["service_level"]) for r in rows]
    theoretical = [as_float(r.get("erlang_c_service_level")) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(agents, simulated, marker="o", linewidth=1.8, label="Simulation")
    valid_theory = [(a, v) for a, v in zip(agents, theoretical) if math.isfinite(v)]
    if valid_theory:
        ax.plot([x[0] for x in valid_theory], [x[1] for x in valid_theory],
                marker="s", markerfacecolor="none", markersize=7,
                linestyle="--", linewidth=1.5, label="Erlang C")
    ax.axhline(0.8, color="grey", linestyle=":", label="80% target")
    meets = [a for a, value in zip(agents, simulated) if value >= 0.8]
    if meets:
        minimum = min(meets)
        ax.axvline(minimum, color="grey", linestyle="--", alpha=0.5)
        ax.annotate(f"Minimum observed: {minimum} agents",
                    xy=(minimum, simulated[agents.index(minimum)]),
                    xytext=(6.3, 0.95), textcoords="data", fontsize=9,
                    arrowprops={"arrowstyle": "->", "color": "grey", "lw": 0.8})
    ax.set(title="Staffing search: minimum agents for the 80% service target",
           xlabel="Agents per shift", ylabel="Calls answered within 30 seconds", ylim=(0, 1.02))
    ax.set_xticks(agents)
    ax.text(0.02, 0.06, "1–6 agents: unstable queue", transform=ax.transAxes,
            fontsize=8, color="dimgray")
    ax.grid(True, alpha=0.25)
    ax.legend()
    save_figure(fig, "staffing_service_level.png")


def main() -> None:
    primary, sweeps = load_timing_rows()
    print(f"Loaded {len(primary)} primary timing rows and {len(sweeps)} parameter-sweep rows.")
    for mode in ("strong", "weak"):
        summary = summarize(primary, mode)
        if summary:
            write_rows(CSV_DIR / f"analysis_{mode}_summary.csv", summary)
            plot_scaling(summary, mode)
            plot_speedup_efficiency(summary, mode)
            if mode == "strong":
                plot_amdahl(summary)
                plot_derived_parallel_overhead(summary)
        else:
            print(f"No {mode}-scaling data available.")
    plot_parameter_sweeps(primary, sweeps)
    plot_measured_overhead()
    plot_erlang_validation()
    plot_staffing()
    print("Analysis complete. Missing experiments were skipped, not fabricated.")


if __name__ == "__main__":
    main()
