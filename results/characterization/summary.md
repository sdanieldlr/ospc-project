# Workload characterization (job 42735)

**Conclusion: the sequential baseline is CPU-bound.** It is not limited by memory or I/O.

Run: full-size sequential baseline, 2,400 replications × 300,000 calls (720 million calls), 9 agents, seed 42.
Node `fortran` (AMD EPYC 9755, 2 × 128 cores, 2 hardware threads per core), 2 Slurm CPUs (1 physical core), 8 GB.
Load average at start: 104.7 (shared node).

## Evidence

| Measure | Value | Source |
|---|---|---|
| Elapsed time | 1,339 s (22 min 19 s) | `time_v_42735.txt` |
| User time | 1,336 s | `time_v_42735.txt` |
| System time | 2.9 s (0.2% of elapsed) | `time_v_42735.txt` |
| CPU used | 99% of one CPU | `time_v_42735.txt` |
| Peak memory (max RSS) | 370 MB (≈ 4.6% of the 8 GB requested) | `time_v_42735.txt`, `sacct_42735.txt` (382,424 K) |
| File system inputs / outputs | 0 / 0 | `time_v_42735.txt` |
| Context switches | 838 voluntary, 1,848 involuntary in 22 min | `time_v_42735.txt` |
| Time spent in system calls | ≈ 0.22 s in total | `strace_c_42735.txt` |
| Most frequent system calls | `brk` (5,510), `mmap` (3,556), `munmap` (3,323): memory allocation | `strace_c_42735.txt` |
| Whole job (3 steps) | Elapsed 41:56, TotalCPU 41:56, CPUTime 1:23:52 | `sacct_42735.txt` |

## Interpretation

- **Processor:** user time ≈ elapsed time and CPU use is 99%: the core is busy computing the whole time.
  The program never waits for disk or network.
- **Memory:** peak memory is small and stays the same as the run gets longer, because each replication's
  lists are freed before the next one. The `brk`/`mmap`/`munmap` calls are Python allocating and freeing
  those lists; together they take less than a second.
- **I/O:** no file reads or writes during the run (the few `read`/`openat` calls are Python importing modules).
- **sacct:** TotalCPU equals Elapsed, so exactly one CPU was busy. CPUTime is twice Elapsed because 2 CPUs
  (two hardware threads of one core) were allocated: the program is single-threaded and uses only one of them.
- Running under `strace` did not slow the program down noticeably, because it makes almost no system calls.
- The simulated service level is 0.8811, equal to the Erlang C value for 9 agents (88.11%).

**Consequence for parallelization:** the work is pure Python computation on independent replications, so
spreading replications over separate processes is the right strategy. Threads would not help pure-Python code
because of the Global Interpreter Lock.

## Note on timing

This run took 1,339 s, about twice the 647 s the team measured earlier for one pool worker on node `haskell`.
Likely causes: the shared node (load ≈ 105) and the other hardware thread of the same physical core being used
by another job. This is why scaling runs are repeated and record the node load.
