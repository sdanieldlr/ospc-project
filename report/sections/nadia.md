# Scaling results (Nadia)

**Setup.** Numbers come from Slurm job 41989 (node julia, 64 allocated Slurm CPUs, 5 repetitions, medians); every run matched the sequential result. Strong scaling: 2,400 replications of 300,000 calls. Weak scaling: 60 replications per worker. The same workload on one core took 647 to 1,339 s in different jobs, so we compare only within one job.

**Scaling.** Strong scaling falls from 830 s (1 worker) to 60 s (32 workers): speedup 13.9, efficiency 43%. Efficiency is 99% at 2 workers, 86% at 4, 66% at 8 and 67% at 16. Weak scaling stays near 18 to 19 s up to 8 workers (94% efficiency), then reaches 24.5 s at 16 workers (75%) and 28.4 s at 32 (64%).

**Hardware threads and memory (negative result).** The node reports two hardware threads per core, but the exact physical-core allocation was not recorded. Performance can still improve at higher worker counts (Sergio's Cython version gains 28% from 32 to 64 workers). The pool instead gets slower: 74 s in strong scaling (efficiency 17%) and 115 s in weak scaling (16%). A sequential run peaks at 370 MB (David) and job 41989 reported a batch-step MaxRSS of approximately 10.54 GiB against 8 GiB requested, so memory pressure is an untested candidate.

**Overhead.** Pool start-up takes 2 ms with 1 worker, 20 ms with 32 and 40 ms with 64; shutdown takes 1 to 7 ms (job 43584). Generating the call data takes 0.086 s per replication, about 207 s for all 2,400, and runs in parallel inside each worker. The overhead derived from the scaling runs, T(p) - T(1)/p, reaches 61 s at 64 workers, so start-up does not explain the losses; contention is a possible cause, which we did not test.

**Amdahl.** The serial fraction implied by each point is not constant (0.7% at 2 workers, 7.5% at 8, 4.2% at 32). A fit over all points gives 5.9% (maximum speedup about 17x), while David's profile finds only 0.006% serial code, so serial code does not explain the losses; contention and hardware are possible causes, which we did not test.

**Outliers (kept).** At 16 workers, repetitions 1 and 2 were 29% and 23% slower than the median; at 64 workers repetition 1 was 12% slower; in weak scaling with 1 worker repetition 3 was 42% slower. The node was shared (load1 100 to 190), so interference from other jobs is the most likely cause, but we have no direct evidence.
