# Call-Centre Staffing Simulation

**Group 4:** Leyre Agudo, Sergio de los Reyes, Nadia Gherab, David Villegas, Harutyun Yeranyan, and Jin Hui Zhao Ye.

**Research question:** How many call-centre agents per shift are needed to answer at least 80% of calls within 30 seconds, using the fewest agents possible?

## Project overview

This project models a multi-agent call centre as an M/M/c queue and compares a sequential reference implementation with three parallel approaches: a process pool, NumPy-batched simulation, and a Cython simulation kernel. Each parallel run consists of independent replications; calls within an individual replication remain sequential because each event depends on earlier agent availability.

The model uses synthetic arrivals and service times, making experiments reproducible with fixed random seeds. The benchmark runner checks parallel results against a sequential reference and records timing, workload, service-level, machine, Slurm-job, and load information.

## Model and assumptions

| Parameter | Default |
|---|---:|
| Arrival rate | 2 calls/minute |
| Mean service time | 180 seconds |
| Agents in the benchmark workload | 9 |
| Waiting-time target | 30 seconds |
| Required service level | At least 80% |

- **Arrivals:** exponentially distributed inter-arrival times, forming a constant-rate Poisson process.
- **Service:** exponentially distributed service durations with a configurable mean.
- **Queue discipline:** first-in, first-out (FIFO).
- **Agents:** identical servers; a call starts immediately if an agent is free and otherwise waits for the earliest available agent.
- **Randomness:** independent replications use deterministic child seeds generated with NumPy `SeedSequence.spawn`.

The current model assumes a constant arrival rate. It does **not** implement hour-by-hour arrival profiles, customer abandonment, agent breaks, or shift changes. The model therefore evaluates the stated M/M/c assumptions; it does not yet produce a complete intraday staffing schedule for a real call centre.

## Implementations

| Version | Main files | Approach |
|---|---|---|
| Sequential reference | `src/baseline.py`, `src/sim_core.py` | Event-by-event simulation; correctness reference |
| Process pool | `src/parallel_pool.py` | Independent replications distributed with `ProcessPoolExecutor` |
| NumPy | `src/parallel_numpy.py` | Vectorised batches across independent replications; batches can be distributed with `ThreadPoolExecutor` |
| Cython | `src/parallel_cython.py`, `src/sim_cython.pyx` | Compiled event-simulation kernel; supports both process-pool and GIL-releasing thread backends |

## Repository structure

```text
ospc-project/
├── README.md
├── AI_USE.md
├── requirements.txt
├── setup.py
├── analysis/
│   └── make_figures.py
├── jobs/
│   ├── benchmark.sbatch
│   ├── characterize.sbatch
│   ├── erlang_validation.sbatch
│   ├── numpy_full_comparison.sbatch
│   ├── numpy_scaling.sbatch
│   ├── smoke.sbatch
│   └── staffing.sbatch
├── report/
│   └── sections/
├── runs/
│   ├── benchmark.py
│   ├── erlang_validation.py
│   ├── profile_baseline.py
│   └── staffing.py
├── src/
│   ├── baseline.py
│   ├── data_gen.py
│   ├── metrics.py
│   ├── parallel_cython.py
│   ├── parallel_numpy.py
│   ├── parallel_pool.py
│   ├── sim_core.py
│   ├── sim_cython.pyx
│   └── __init__.py
├── tests/
│   ├── test_correctness.py
│   ├── test_cython.py
│   ├── test_erlang_validation.py
│   ├── test_leyre_equivalence.py
│   └── test_metrics.py
└── results/
    ├── characterization/
    ├── csv/
    ├── logs/
    ├── plots/
    ├── chunk_sweep.sbatch
    ├── chunk_diagnostics.sbatch
    └── chunk_diagnostics_41985.jsonl
```

The `results/` directory retains raw CSVs, logs, plots, and the one-off chunk-diagnostic scripts used for the recorded experiments. Generated build files and local virtual environments are not part of the repository.

## Cluster setup (IE University)

Run the following commands in a Linux terminal on the IE HPC cluster, from the directory in which you want to keep the repository. The Slurm scripts use `~/venv` by default. Set `OSPC_VENV` to use a different virtual environment.

```bash
git clone https://github.com/sdanieldlr/ospc-project.git
cd ospc-project
python3 -m venv ~/venv
source ~/venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p results/logs results/csv results/plots
```

The Cython extension must be built on the target Linux environment before running Cython tests or benchmarks. A working C/C++ compiler toolchain is required:

```bash
gcc --version
python setup.py build_ext --inplace
```

If the repository is already cloned, update it with `git pull --ff-only origin main` from the `main` branch rather than cloning it again.

## Fresh-clone reproducibility

On 13 December 2026, Slurm job 45195 completed successfully
on node fortran using four allocated CPUs and a newly created
Python 3.11.4 virtual environment.

- Cython extension compiled successfully.
- All 68 tests passed.
- Process pool, NumPy and Cython smoke runs completed.
- Slurm exit code: 0:0.
- Total job runtime: 7 seconds.

The compiler emitted a non-fatal allocation-size warning.

The dependency versions for this verification are recorded in
`requirements-tested.txt`. These versions describe the final
verification environment, not all historical benchmark environments.

Logs: `results/logs/ospc-smoke-45195.out` and
`results/logs/sacct_45195.txt`.

## Smoke test and correctness

Submit the short cluster integration test from the project root:

```bash
sbatch jobs/smoke.sbatch
```

The script requests the CPU partition, 64 CPUs, 8 GB of memory, and a five-minute time limit. It builds the Cython extension, runs the complete test suite, and runs small process-pool, NumPy, and Cython benchmark cases. It exits unsuccessfully if the test suite or any benchmark command fails, or if its measured elapsed time reaches five minutes.

The `results/logs/` directory must exist **before** `sbatch` is submitted because Slurm opens its output file before the job script begins. The setup commands above create it. The smoke-test log is named `results/logs/ospc-smoke-<job-id>.out`.

Run tests manually after activating the environment:

```bash
source ~/venv/bin/activate
python -m pytest -q
```

**Cluster validation recorded on 4 December 2026:** smoke job `42271` completed successfully. The full suite reported 58 passing tests, and the small process-pool, NumPy, and Cython runs completed. The smoke job is a functional check, not a performance experiment.

## Submitting benchmark jobs

Submit benchmark jobs from the repository root. `jobs/benchmark.sbatch` requests the CPU partition, one task, 64 CPUs per task, 8 GB RAM, and a 12-hour limit. It activates `~/venv`, limits numerical-library thread counts to one, and forwards all remaining arguments to `runs/benchmark.py`.

Before submitting, ensure the log and CSV directories exist:

```bash
mkdir -p results/logs results/csv
```

Check the available cluster partitions and your job queue with:

```bash
sinfo -o "%P %a %l %D"
squeue -u "$USER"
```

The benchmark jobs request up to 64 Slurm CPUs. The recorded nodes report two hardware threads per core; the exact physical-core mapping for each Slurm allocation is not recorded in the CSVs, so interpret worker counts alongside the node and load metadata. Stop the JupyterLab server before submitting large jobs, as the interactive server uses CPUs under your account's allocation. Do not submit duplicate jobs while an earlier job is queued or running.

### Benchmark command-line options

See the current parser and defaults with:

```bash
python runs/benchmark.py --help
```

The benchmark supports `--version pool|numpy|cython`; `--mode strong|weak|both|overhead`; `--workers`; `--replications`; `--replications-per-worker`; `--calls`; `--reps`; `--chunksize`; `--batch-size`; `--agents`; `--arrival-rate`; `--service-time`; `--seed`; `--target-wait`; `--datagen-sample`; and `--tag`.

### Small benchmark-script validation

This small run checks that the Slurm benchmark wrapper forwards arguments and writes a CSV. It is not part of the final performance dataset:

```bash
sbatch --cpus-per-task=4 --time=00:05:00 jobs/benchmark.sbatch \
  --version pool --mode strong --workers 1 4 \
  --replications 12 --calls 2000 --reps 1 \
  --agents 9 --seed 42 --tag validation
```

Cluster validation recorded on 4 December 2026: job `42289` completed with exit code `0:0` and wrote a validation CSV. The job used a four-CPU override for this small check; it is not a scaling result.

### Process-pool strong scaling

Hold the total workload fixed at 2,400 replications with 300,000 calls per replication, and use at least five timed repetitions:

```bash
sbatch jobs/benchmark.sbatch \
  --version pool --mode strong \
  --workers 1 2 4 8 16 32 64 \
  --replications 2400 --calls 300000 --reps 5 --tag cluster
```

### Process-pool weak scaling

Keep 60 replications per worker, with 300,000 calls per replication:

```bash
sbatch jobs/benchmark.sbatch \
  --version pool --mode weak \
  --workers 1 2 4 8 16 32 64 \
  --replications-per-worker 60 --calls 300000 --reps 5 --tag cluster
```

### NumPy strong and weak scaling

The recorded full-workload NumPy experiments used batch size 512,
five repetitions per worker count, and separate Slurm jobs.

Strong scaling (job 44028):

```bash
sbatch --job-name=numpy-strong --mem=32G jobs/numpy_scaling.sbatch \
  --version numpy --mode strong \
  --workers 1 2 4 8 16 32 64 \
  --replications 2400 --calls 300000 \
  --reps 5 --batch-size 512 --seed 42 --tag full_scaling
```

Weak scaling (job 44030):

```bash
sbatch --job-name=numpy-weak --mem=48G jobs/numpy_scaling.sbatch \
  --version numpy --mode weak \
  --workers 1 2 4 8 16 32 64 \
  --replications-per-worker 60 --calls 300000 \
  --reps 5 --batch-size 512 --seed 42 --tag full_scaling
```

Both jobs check every measured result against a sequential reference.

### Cython strong and weak scaling

```bash
sbatch jobs/benchmark.sbatch \
  --version cython --mode both \
  --workers 1 2 4 8 16 32 64 \
  --replications 2400 --replications-per-worker 60 \
  --calls 300000 --reps 5 --tag cluster
```

### Direct overhead measurements

The `overhead` mode measures process-pool startup/shutdown and data generation separately:

```bash
sbatch jobs/benchmark.sbatch \
  --mode overhead --workers 1 2 4 8 16 32 \
  --replications 2400 --calls 300000 --reps 5 \
  --datagen-sample 10 --tag cluster
```

It writes separate `overhead_pool_*.csv` and `overhead_datagen_*.csv` files. This is different from the **derived parallel overhead** calculated from strong-scaling medians as `T(p) - T(1)/p`.

### Chunk-size and batch-size sweeps

The archived NumPy batch-size sweep (jobs 42758–42761) used separate allocations on different nodes. It is useful for exploration, but it does not isolate batch size from node and load differences. For a controlled retest, put all four runs in **one Slurm job** so they execute sequentially on the same allocated node. For example, save the following as `jobs/numpy_batch_sweep.sbatch` and submit it once with `sbatch jobs/numpy_batch_sweep.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=numpy-batch-sweep
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=results/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/venv/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

for batch in 8 32 128 512; do
  python -u runs/benchmark.py \
    --version numpy --mode strong --workers 1 2 4 8 16 32 \
    --replications 2400 --calls 30000 --reps 5 \
    --batch-size "$batch" --seed 42 --tag "batch_sweep_${batch}"
done
```

Each batch setting is written to its own CSV because the tag includes the batch size. Create `results/logs/` before submitting the job. The same allocation and fixed workload make this a fairer comparison, although the order of the four configurations can still interact with changing node load.

For process-pool chunk-size measurements, use `results/chunk_sweep.sbatch`; `results/chunk_diagnostics.sbatch` reproduces the separate worker-diagnostics experiment and expects the recorded `results/csv/chunk_sweep_41972.csv` input. The chunk experiment scripts use `~/venv` by default and support the `OSPC_VENV` environment variable. The tested chunk values were 1, 2, 5, 10, 18 (the original default), 19, and 75.


#### Recorded process-pool chunk-size sweep

The recorded sweep fixes the workload at 32 workers, 2,400
replications, and 300,000 calls per replication. Each configuration
was timed five times.

| Chunk size | Median runtime (s) |
|---:|---:|
| 1 | 46.394 |
| 2 | 41.487 |
| 5 | 40.925 |
| 10 | 42.781 |
| 18 | 44.743 |
| 19 | 41.846 |
| 75 | 50.609 |

Chunk size 5 produced the lowest median runtime among the seven
tested values. This is the best observed configuration in this sweep,
not a universal optimum. The separate worker diagnostics showed that
the median replication active fraction rose from 90.23% at chunk size
18 to 96.96% at chunk size 5, while the median maximum completion gap
fell from 5.62 to 2.01 seconds. This active fraction describes how long
replications remained active; it is not a measurement of hardware CPU
utilization. A four-value NumPy batch-size sweep is also available,
but it used separate allocations on different nodes and is therefore
treated as exploratory rather than a controlled comparison.

## Monitoring and inspecting jobs

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,CPUTimeRAW,MaxRSS
cat results/logs/ospc-benchmark-JOB_ID.out
```

Replace `JOB_ID` with the actual Slurm job ID. Use `sacct` to distinguish elapsed time from scheduler-accounted CPU time and memory use. Preserve raw CSVs and logs; do not remove outliers without explaining node load or other contention.

## Generating figures and summary tables

After the benchmark CSV files have been collected, run:

```bash
python analysis/make_figures.py
```

The analysis script reads available experiment CSVs and writes plots under `results/plots/` and summary tables under `results/csv/`. It covers:

- Strong- and weak-scaling runtime plots using medians and min–max bars on a logarithmic y-axis, so both the pool and faster Cython runs remain visible.
- Speedup and parallel efficiency, with batch size and node labels retained for NumPy series.
- Least-squares Amdahl fits for complete series with at least three worker counts and no measured slowdown; every point in each eligible series is used.
- Chunk-size and NumPy batch-size comparisons when sweep data exists (the NumPy sweep is marked as cross-node and exploratory).
- Derived parallel overhead from strong-scaling measurements.
- Direct process-pool startup/shutdown and data-generation overhead when their CSVs exist.
- Erlang C versus simulation validation and the staffing-search service-level plot when their CSVs exist.

Smoke-test and validation-tagged CSVs are excluded from primary performance summaries. Missing experiments are reported and skipped rather than replaced with invented measurements. If an experiment's plot is absent, check that its CSV exists and uses the expected columns.

For within-implementation strong scaling, speedup is `T(1)/T(p)` and efficiency is speedup divided by `p`. This uses the one-worker runtime of the same implementation, not the genuine sequential reference. Speedups against the sequential reference are reported separately. For weak scaling, the workload grows proportionally with workers; scaled speedup is `p × T(1)/T(p)` and weak-scaling efficiency is `T(1)/T(p)`.

## Generated result figures

The main figures are regenerated from the raw CSV files by `python analysis/make_figures.py`:

![Strong-scaling runtime comparison](results/plots/strong_scaling_all_versions.png)

![Strong-scaling speedup and efficiency](results/plots/strong_speedup_efficiency.png)

![Weak-scaling runtime comparison](results/plots/weak_scaling_all_versions.png)

![Amdahl fits using all eligible worker-count points](results/plots/amdahl_fit_all_points.png)

![Staffing search and 80% target](results/plots/staffing_service_level.png)

![Process-pool chunk-size sweep](results/plots/chunk_size_sweep.png)

![Exploratory NumPy batch-size sweep](results/plots/batch_size_sweep.png)

![Erlang C analytical validation](results/plots/erlang_c_validation.png)

The historical `strong_scaling_cluster.png` and `weak_scaling_cluster.png` files are retained as process-pool-only plots from the earlier dataset. Use the `*_all_versions.png` files above for the current multi-implementation comparison.

## Erlang C analytical validation

Run the analytical comparison with:

```bash
python runs/erlang_validation.py
```

The validation script uses 20 replications of 200,000 calls per staffing level and discards the first 10,000 calls of each replication as warm-up. It compares simulated service-level means and 95% confidence intervals with the steady-state Erlang C value for 7–12 agents. Under the default parameters, the theoretical service level is approximately 74.42% for eight agents and 88.11% for nine agents; nine is the minimum theoretical staffing level meeting the 80% target. The output is saved to `results/csv/erlang_validation.csv`, with the generated explanation in `report/sections/leyre.md`.

## Existing benchmark results and interpretation

The archived process-pool dataset in the repository contains five timed repetitions for each worker count from 1 to 32. The following values are medians from that dataset; they are **process-pool results**, not a comparison of all implementations.

### Strong scaling

The fixed workload is 2,400 replications × 300,000 calls per replication (720 million simulated calls per timed run).

| Workers | Median runtime (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 647.18 | 1.00× | 100.0% |
| 2 | 322.61 | 2.01× | 100.3% |
| 4 | 168.60 | 3.84× | 96.0% |
| 8 | 92.60 | 6.99× | 87.4% |
| 16 | 62.15 | 10.41× | 65.1% |
| 32 | 45.13 | 14.34× | 44.8% |

The 32-worker median is about 93% lower than the one-worker median. Efficiency decreases as worker count increases. The 100.3% value at two workers is a small measurement effect and should not be interpreted as general superlinear scaling.

### Weak scaling

The workload increases with the number of workers, with 60 replications per worker and 300,000 calls per replication.

| Workers | Total replications | Median runtime (s) | Scaled speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 60 | 17.63 | 1.00× | 100.0% |
| 2 | 120 | 17.76 | 1.99× | 99.3% |
| 4 | 240 | 17.81 | 3.96× | 99.0% |
| 8 | 480 | 19.15 | 7.37× | 92.1% |
| 16 | 960 | 22.86 | 12.34× | 77.1% |
| 32 | 1,920 | 35.80 | 15.76× | 49.3% |

Runtime stays close to constant through four workers, then rises as the workload and worker count grow. At 32 workers the median is 35.80 seconds and weak-scaling efficiency is 49.3%.

The archived log identifies the host as `haskell`, with an AMD EPYC 9755 processor, and records a 40-CPU request for that earlier experiment. These historical measurements must not be described as having used the newer 64-CPU job request.

PR #17 (Slurm job 41989) has now been merged. Its additional measurements are presented separately below. Keep this experiment distinct from the earlier archived dataset because the node and shared-load conditions differ.


### Additional process-pool cluster run (Slurm job 41989)

The additional results were produced on node `julia` with a 64-CPU
Slurm request (AMD EPYC 9745 host, two hardware threads per core).
The exact physical-core mapping for the allocation was not recorded.
Five timed repetitions were performed at each worker count from 1 to 64.

Every run matched the sequential result, and the log contained no
WARNING messages. The recorded node load1 ranged from approximately 98.8 to 189.5
on the shared node, which is an important limitation when interpreting
the timings.

#### Strong scaling

The total workload remains fixed at 2,400 replications with
300,000 calls per replication.

| Workers | Median runtime (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 830.025 | 1.000x | 100.00% |
| 2 | 418.116 | 1.985x | 99.26% |
| 4 | 241.732 | 3.434x | 85.84% |
| 8 | 158.125 | 5.249x | 65.61% |
| 16 | 77.306 | 10.737x | 67.11% |
| 32 | 59.692 | 13.905x | 43.45% |
| 64 | 74.418 | 11.154x | 17.43% |

The fastest configuration was 32 workers. Increasing to 64 workers
increased median runtime from 59.69 to 74.42 seconds. The loss of
performance may reflect CPU contention or oversubscription at the
64-worker setting. However, the allocation's exact physical-core
binding was not recorded, and the high shared-node load is a major
confounding factor; the data does not establish a single cause.

#### Weak scaling

The workload increases proportionally with worker count, with
60 replications per worker and 300,000 calls per replication.

| Workers | Total replications | Median runtime (s) | Scaled speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 60 | 18.270 | 1.000x | 100.00% |
| 2 | 120 | 18.510 | 1.974x | 98.70% |
| 4 | 240 | 18.817 | 3.884x | 97.09% |
| 8 | 480 | 19.402 | 7.533x | 94.17% |
| 16 | 960 | 24.453 | 11.954x | 74.71% |
| 32 | 1,920 | 28.366 | 20.611x | 64.41% |
| 64 | 3,840 | 115.416 | 10.131x | 15.83% |

Runtime remains relatively stable up to eight workers, then increases
as the workload grows. At 64 workers, median runtime rises sharply
to 115.42 seconds. This indicates poor weak-scaling performance
under the conditions of this run.

The earlier archived experiment on node `haskell` and this newer run
on node `julia` should remain separately identified in the figures
and discussion. They were conducted under different cluster and
node-load conditions, so their timings are not a controlled
hardware-only comparison.

### Cython strong and weak scaling (Slurm jobs 43255 and 43256)

The Cython kernel was benchmarked on node `fortran` (AMD EPYC 9755) using its process-pool backend, the same 2,400 × 300,000-call strong-scaling workload, and 60 replications per worker for weak scaling. Each worker count had five timed repetitions; all measured results matched the sequential reference. The optional GIL-releasing thread backend is implemented but was not used for these cluster measurements.

#### Strong scaling

| Workers | Median runtime (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 14.286 | 1.00× | 100.0% |
| 2 | 7.203 | 1.98× | 99.2% |
| 4 | 3.715 | 3.85× | 96.1% |
| 8 | 1.847 | 7.73× | 96.7% |
| 16 | 1.135 | 12.59× | 78.7% |
| 32 | 0.693 | 20.61× | 64.4% |
| 64 | 0.541 | 26.42× | 41.3% |

The Cython runtime decreases throughout the measured range. Efficiency declines at higher worker counts, but the measured 64-worker speedup is 26.42×.

#### Weak scaling

| Workers | Total replications | Median runtime (s) | Scaled speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 60 | 0.372 | 1.00× | 100.0% |
| 2 | 120 | 0.375 | 1.98× | 99.2% |
| 4 | 240 | 0.379 | 3.92× | 98.1% |
| 8 | 480 | 0.384 | 7.75× | 96.9% |
| 16 | 960 | 0.499 | 11.92× | 74.5% |
| 32 | 1,920 | 0.540 | 22.02× | 68.8% |
| 64 | 3,840 | 0.755 | 31.48× | 49.2% |

Runtime remains close to constant through eight workers, then rises as the workload increases. The 64-worker median is 0.755 seconds, compared with 0.372 seconds at one worker.

### NumPy experiments (Slurm jobs 42758–42761, 43465 and 43528)

Four batch sizes (8, 32, 128 and 512) were tested with 2,400 replications, 30,000 calls per replication, worker counts 1–32, and five timed repetitions per worker count. These were separate jobs on different nodes: batch 8 and 128 on `julia` (AMD EPYC 9745), batch 32 on `fortran` (AMD EPYC 9755), and batch 512 on `haskell` (AMD EPYC 9755). The recorded load also varied. The chart is therefore exploratory and **must not be used to claim that one batch size is definitively faster** than another. A controlled retest would need all batch sizes on the same node under comparable load.

A separate full-workload comparison (job 43528) used batch size 512, 2,400 replications and 300,000 calls per replication on `fortran`. It measured five repetitions at one and two workers:

| Configuration | Median runtime (s) | Speedup versus sequential reference |
|---|---:|---:|
| Sequential reference | 660.105 | 1.00× |
| NumPy, 1 worker | 39.862 | 16.56× |
| NumPy, 2 workers | 35.830 | 18.42× |

The sequential runtime is a single measured observation, while the NumPy runtimes are medians of five measurements. Job 43465 is retained as a separate experiment and is not pooled with job 43528. All ten NumPy outputs in job 43528 matched the sequential reference. This earlier comparison is retained separately from the new full scaling experiments.

### Full NumPy scaling (jobs 44028 and 44030)

Both jobs used batch size 512, 64 allocated CPUs, 300,000 calls per replication and five repetitions per worker count. All 70 measurements matched their sequential references.

| Workers | Strong median (s) | Weak median (s) |
|---:|---:|---:|
| 1 | 49.903 | 2.009 |
| 2 | 33.757 | 2.818 |
| 4 | 36.320 | 4.575 |
| 8 | 34.847 | 7.746 |
| 16 | 35.867 | 12.802 |
| 32 | 35.827 | 43.810 |
| 64 | 36.009 | 95.975 |

Two workers achieved the best strong-scaling median of 33.757 s, giving 1.48x scaling relative to one NumPy worker and 26.42x speedup against the same-job sequential reference (891.940 s).

Batch size 512 limits strong scaling to five independent batches. Weak-scaling efficiency falls to 2.09% at 64 workers. High shared-node load, GIL contention and memory bandwidth are possible additional limitations.

Strong scaling ran on julia and weak scaling on fortran. Peak batch-step memory was 14.96 and 22.11 GiB, respectively.

Reproduction script: `jobs/numpy_scaling.sbatch`.

### Direct overhead measurements (Slurm job 43584)

Pool startup and shutdown were measured separately on node julia,
with five repetitions at each worker count from 1 to 64.

| Workers | Startup (ms) | Shutdown (ms) |
|---:|---:|---:|
| 1 | 2.157 | 1.309 |
| 2 | 2.968 | 1.545 |
| 4 | 3.669 | 1.802 |
| 8 | 5.869 | 1.919 |
| 16 | 9.826 | 2.395 |
| 32 | 19.639 | 3.956 |
| 64 | 39.765 | 6.894 |

Data generation took a median of 0.086244 seconds per replication,
equivalent to an estimated 207 seconds for 2,400 replications if
performed sequentially. This estimate is based on samples of ten
replications, repeated five times.

Startup and shutdown alone cannot explain the observed scaling losses.
Contention, scheduling overhead and memory pressure are possible causes,
but their individual effects were not isolated.

![Measured pool overhead](results/plots/overhead_pool_startup_shutdown.png)

![Measured data-generation cost](results/plots/overhead_data_generation.png)

### Amdahl fits across the measured points

`analysis/make_figures.py` fits Amdahl's model separately to each eligible strong-scaling series, using every available worker-count point in that series. The current fits are:

| Dataset | Points used | Fitted serial fraction | Theoretical maximum speedup | RMSE |
|---|---:|---:|---:|---:|
| Archived process pool | 6 (1–32 workers) | 3.85% | 26.00× | 0.336 |
| Process pool, job 41989 | 7 (1–64 workers) | 5.86% | 17.08× | 1.594 |
| Cython, job 43255 | 7 (1–64 workers) | 2.14% | 46.67× | 0.698 |
| NumPy, job 44028 | 7 (1–64 workers) | 67.94% | 1.47× | 0.118 |

The job 41989 fit includes all seven observations, including the 64-worker slowdown. NumPy's batch-sweep series are not fitted: several measured speedups are below 1, while the basic Amdahl model cannot represent a slowdown caused by parallel overhead or contention. The earlier two-point NumPy comparisons are excluded from fitting. Job 44028 uses all seven worker counts. Its fitted serial fraction reflects limited batch concurrency and other scaling losses. These fitted serial fractions are descriptive parameters of the measured curves, not direct measurements of the code's literal serial fraction.

### Staffing search and Erlang C cross-check (Slurm job 43260)

The staffing search used 2,400 replications × 300,000 calls per replication, with the same random seed for each agent count. It stopped at the first count meeting the 80% target:

| Agents | Simulated service level | Erlang C service level | Meets 80% target? |
|---:|---:|---:|:---:|
| 7 | 48.04% | 48.04% | No |
| 8 | 74.42% | 74.42% | No |
| 9 | 88.11% | 88.11% | Yes |

Nine agents are therefore the minimum for the stated constant-rate workload. The independent Erlang C validation in `results/csv/erlang_validation.csv` also found that the theoretical values for 7–12 agents fell inside the simulation's 95% confidence intervals. The result is conditional on the M/M/c assumptions; it is not an intraday staffing schedule.

### Sequential-baseline characterization (Slurm job 42735)

The full sequential workload (2,400 × 300,000 calls) took 1,339 seconds on one allocated CPU and used 370 MB peak resident memory. User time was 1,336 seconds and CPU use was 99%, supporting the conclusion that this implementation is CPU-bound rather than I/O-bound. The node's starting load average was 104.7, so this single characterization run should not be treated as a clean cross-node timing baseline.

## Current status (13 December 2026)

- [x] Sequential M/M/c simulation and correctness reference.
- [x] Process-pool, NumPy-batched, and Cython implementations.
- [x] Automated correctness/equivalence tests, including Cython and Erlang C checks.
- [x] Erlang C analytical validation and simulation-based staffing search (nine agents meet the 80% target; eight do not).
- [x] Archived process-pool strong- and weak-scaling dataset (1–32 workers).
- [x] Additional process-pool strong- and weak-scaling results from job 41989 (1–64 workers).
- [x] Cython strong- and weak-scaling results from jobs 43255 and 43256 (1–64 workers).
- [x] NumPy batch-size sweep for four batch settings (8, 32, 128, 512), with cross-node comparability caveat.
- [x] NumPy full-workload comparison at one and two workers (job 43528).
- [x] Process-pool chunk-size sweep and separate worker diagnostics (jobs 41972 and 41985).
- [x] Analysis figures and summary tables regenerated from the available CSVs.
- [x] Cluster validation: job 42271 completed, 58 tests passed, and all three parallel smoke runs executed.
- [x] Small benchmark-wrapper validation: job 42289 completed successfully using a four-CPU override.
- [x] NumPy strong and weak scaling, 1–64 workers (jobs 44028 and 44030).
- [x] Directly measured process-pool startup/shutdown and data-generation overhead (job 43584).
- [x] All six individual report sections are present.
- [x] Latest cluster test result reported by Leyre: 68 tests passed.
- [ ] Assemble the final report PDF (maximum 1,500 words, excluding tables, plots, and references).
- [x] All six individual AI-use entries are present.
- [ ] Confirm the Copilot co-author list against Git history.
- [x] Fresh-clone reproducibility check completed by Harutyun (job 45195): 68 tests passed and all three implementations executed successfully.
- [ ] Prepare the final presentation slides and check consistency with the report.

## AI-use acknowledgement

See [`AI_USE.md`](AI_USE.md). Each team member must complete and verify their own entry from their pull-request notes. List Copilot co-authored commits only when the corresponding `Co-authored-by: GitHub Copilot` trailer is present in the Git history.
