# David — workload characterization, profiling, and NumPy batching

**Characterization.** The full-size sequential baseline (2,400 replications × 300,000 calls) ran for 1,339 s on one core (job 42735). User time was 1,336 s, system time 2.9 s, CPU use 99%, peak memory 370 MB of 8 GB, and there were no file reads or writes. `strace -c` counted only about 0.2 s of system calls, mostly `brk`/`mmap` memory allocation. The workload is therefore CPU-bound pure-Python computation, which points to processes rather than threads.

**Profiling.** On 40 × 100,000 calls, 73% of the time was simulating the queue (heap operations, sorting, per-call records) and 27% was generating the calls. The serial parts (seed spawning, summing) took 0.006%. Amdahl's Law then allows up to 31.9× on 32 workers, so the pool's measured 14.3× is limited by contention and hardware, not by serial code.

**Full-workload comparison.** Job 43528 measured the sequential version and NumPy on the same 2,400 × 300,000 workload in the same job, so both saw the same node conditions: 660.11 s against 35.83 s, an 18.42× speedup. We use this job as the main comparison because separate jobs varied a lot: the same sequential run took 1,339 s in job 42735 and 1,063 s in job 43466.

**Batch-size sweep.** We swept batch sizes 8–512 against 1–32 threads on a smaller workload, 2,400 × 30,000 calls (jobs 42758–42761; full size would have taken over a day). One worker took 45.6 s with batch 8 and 4.2 s with batch 512. Extra threads mostly hurt: with batch 8, four workers were 3.8× slower, because the Python loop holds the GIL. At this size, batch 512 was 28.8× faster than the sequential version (121.0 s, job 43338).
