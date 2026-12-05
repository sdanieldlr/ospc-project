# Call-Centre Staffing Simulation

**Group 4:** Leyre Agudo, Sergio de los Reyes, Nadia Gherab, David Villegas, Harutyun Yeranyan, and Jin Hui Zhao Ye .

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
| Cython | `src/parallel_cython.py`, `src/sim_cython.pyx` | Compiled event-simulation kernel; the benchmark uses the configured default backend |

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
│   └── smoke.sbatch
├── report/
│   └── sections/
├── runs/
│   ├── benchmark.py
│   └── erlang_validation.py
├── src/
│   ├── __init__.py
│   ├── baseline.py
│   ├── data_gen.py
│   ├── metrics.py
│   ├── parallel_pool.py
│   ├── parallel_numpy.py
│   ├── parallel_cython.py
│   ├── sim_core.py
│   └── sim_cython.pyx
├── tests/
│   ├── test_correctness.py
│   ├── test_cython.py
│   ├── test_leyre_equivalence.py
│   └── test_metrics.py
└── results/
    ├── csv/
    ├── logs/
    └── plots/
```

`results/chunk_sweep.sbatch` is also present in the repository as a separate helper for the chunk-size experiment. Check its environment activation path and its owner's latest changes before using it.

## Cluster setup (IE University)

Run the following commands in a Linux terminal on the IE HPC cluster, from the directory in which you want to keep the repository. The reusable Slurm scripts expect a virtual environment at `~/venv`.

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

The cluster limit is 64 Slurm CPUs (32 physical cores plus hardware threads). Stop the JupyterLab server before submitting large jobs, as the interactive server uses CPUs under your account's allocation. Do not submit duplicate jobs while an earlier job is queued or running.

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
  --workers 1 2 4 8 16 32 \
  --replications 2400 --calls 300000 --reps 5 --tag cluster
```

### Process-pool weak scaling

Keep 60 replications per worker, with 300,000 calls per replication:

```bash
sbatch jobs/benchmark.sbatch \
  --version pool --mode weak \
  --workers 1 2 4 8 16 32 \
  --replications-per-worker 60 --calls 300000 --reps 5 --tag cluster
```

### NumPy strong and weak scaling

Use the same workload definition and record the batch size:

```bash
sbatch jobs/benchmark.sbatch \
  --version numpy --mode both \
  --workers 1 2 4 8 16 32 \
  --replications 2400 --replications-per-worker 60 \
  --calls 300000 --reps 5 --batch-size 32 --tag cluster
```

### Cython strong and weak scaling

```bash
sbatch jobs/benchmark.sbatch \
  --version cython --mode both \
  --workers 1 2 4 8 16 32 \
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

Run each value with the same worker count, workload, seed, and repetition count so the comparison is fair. For example, submit separate NumPy jobs for each batch size:

```bash
for batch in 8 32 128 512; do
  sbatch jobs/benchmark.sbatch \
    --version numpy --mode strong --workers 32 \
    --replications 2400 --calls 300000 --reps 5 \
    --batch-size "$batch" --tag batch_sweep
 done
```

For process-pool chunk-size measurements, use the team's `results/chunk_sweep.sbatch` helper after its owner has confirmed that its environment path and options match the current cluster setup. The assigned chunk values are 1, 2, 5, 10, 19 (the existing default), and approximately `n_replications / workers`. Do not run that helper unchanged if it still activates the old `~/ospc-venv` environment; the shared environment used by the current job scripts is `~/venv`.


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
not a universal optimum. A comparable multi-value NumPy batch-size
sweep was not available and is not reported as completed.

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

- Strong- and weak-scaling runtime plots using medians and min–max bars.
- Speedup and parallel efficiency.
- Least-squares Amdahl fitting using available strong-scaling points.
- Chunk-size and NumPy batch-size comparisons when sweep data exists.
- Derived parallel overhead from strong-scaling measurements.
- Direct process-pool startup/shutdown and data-generation overhead when their CSVs exist.
- Erlang C versus simulation validation when its CSV exists.

Smoke-test and validation-tagged CSVs are excluded from primary performance summaries. Missing experiments are reported and skipped rather than replaced with invented measurements. If an experiment's plot is absent, check that its CSV exists and uses the expected columns.

For strong scaling, speedup is `T(1)/T(p)` and efficiency is speedup divided by `p`. For weak scaling, the workload grows proportionally with workers; scaled speedup is `p × T(1)/T(p)` and weak-scaling efficiency is `T(1)/T(p)`.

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
request and 32 real CPU cores. Five timed repetitions were performed
at each worker count from 1 to 64.

Every run matched the sequential result, and the log contained no
WARNING messages. The reported node load1 ranged from 130 to 190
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
performance is consistent with contention when using more workers
than the 32 real CPU cores, although the high shared-node load is
also an important confounding factor.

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

## Current status (5 December 2026)

- [x] Sequential M/M/c simulation and correctness reference.
- [x] Process-pool, NumPy-batched, and Cython implementations.
- [x] Automated correctness tests, including Cython and Erlang C checks.
- [x] Erlang C analytical validation for the stated constant-rate assumptions.
- [x] Archived process-pool strong- and weak-scaling dataset (1–32 workers).
- [x] Additional process-pool cluster results from PR #17, job 41989 (1–64 workers).
- [x] Cluster validation: job 42271 completed, 58 tests passed, and all three parallel smoke runs executed.
- [x] Small cluster validation: job 42289 completed successfully using a four-CPU override.
- [x] Analysis figures and summary tables regenerated using available timing data.
- [x] Process-pool chunk-size sweep completed (seven configurations, five repetitions each).
- [ ] Collect full NumPy and Cython cluster-scaling measurements.
- [ ] Complete a comparable NumPy batch-size sweep.
- [ ] Collect directly measured process-pool and data-generation overhead.
- [ ] Complete all individual report sections and assemble the final report PDF (maximum 1,500 words, excluding tables, plots, and references).
- [ ] Run the fresh-clone reproducibility check on the cluster with Leyre.

## AI-use acknowledgement

See [`AI_USE.md`](AI_USE.md). Each team member must complete and verify their own entry from their pull-request notes. List Copilot co-authored commits only when the corresponding `Co-authored-by: GitHub Copilot` trailer is present in the Git history.
