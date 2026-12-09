# Harutyun — Parallelization design and chunk-size analysis

The process-pool implementation distributes independent simulation replications across workers using Python's ProcessPoolExecutor. Processes were selected instead of threads because the Global Interpreter Lock (GIL) limits concurrent execution of CPU-bound Python code. Calls within each replication remain sequential because agent availability depends on preceding events. Independent random seeds generated through SeedSequence ensure reproducibility across worker counts.

The NumPy approach instead vectorizes calculations across batches of independent replications and distributes these batches across threads. Larger batches reduce the number of Python-level iterations across replications but increase memory requirements and may reduce scheduling flexibility.

Chunk size determines how many replications are assigned together to a process-pool worker. Seven chunk sizes were evaluated using 32 workers, 2,400 replications and 300,000 calls per replication, with five measurements per configuration. All outputs matched the sequential reference.

Chunk size 5 achieved the lowest observed median runtime of 40.93 seconds, compared with 44.74 seconds for the original default of 18, representing an 8.53% runtime reduction. Chunk size 75 produced the highest median runtime of 50.61 seconds.

Independent worker diagnostics showed that reducing the chunk size from 18 to 5 increased the median replication active fraction from 90.23% to 96.96% and reduced the median maximum worker completion gap from 5.62 to 2.01 seconds. These measurements indicate improved workload distribution rather than direct hardware utilization.

Very small chunks can introduce additional scheduling overhead, while larger chunks limit dynamic redistribution. Chunk size 5 provided the best observed balance for this workload, although overlapping runtime distributions and shared-node contention prevent claiming a universal optimum.

A supplementary full-workload NumPy benchmark used batch size 512 with five measurements per worker count. Median runtimes were 39.86 seconds with one worker and 35.83 seconds with two, compared with a sequential reference of 660.11 seconds measured within the same job. The two-worker configuration achieved an 18.42x speedup, with all outputs matching the sequential reference.

Full NumPy scaling subsequently covered 1–64 workers. Two workers achieved the best median of 33.76 seconds, giving 26.42x speedup against the same-job sequential reference. Weak-scaling efficiency fell to 2.09% at 64 workers. Fixed batch size limited concurrency.

Cluster evidence: Slurm jobs 41972, 41985, 43528, 44028 and 44030.
