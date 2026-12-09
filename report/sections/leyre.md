# Leyre — correctness and Erlang C validation

This section checks that the simulation is correct, not just fast. First, tests/test_metrics.py checks the Erlang C formulas: 9 agents give a service level of 0.8811, 8 agents give 0.7442, the minimum is 9, and unstable or invalid inputs raise errors. Second, tests/test_correctness.py checks that the process pool, NumPy and Cython versions reproduce the sequential result for several worker, chunk and batch sizes, including their command lines: answered_within_target matches exactly and average_wait_sec matches within a relative tolerance of 1e-9. Third, runs/erlang_validation.py simulates 7–12 agents with 20 seeds of 200,000 calls each, discards the first 10,000 calls as warm-up, and compares the mean service level and its 95% confidence interval with Erlang C (Slurm job 44031). The formula lies inside the interval for every staffing level, and 9 is the minimum.

Averages can differ in the last digits because floating-point addition is not associative: workers and batches add the waits in a different order. Counts are integers, so they match exactly.

Each replication takes its seed from SeedSequence(seed).spawn(n_replications)[i]. The streams are independent and depend only on i, not on the worker, so results do not change with the number of workers.

| Agents | Simulated service level | 95% CI across replications | Erlang C | Inside CI? |
|---:|---:|:---:|---:|:---:|
| 7 | 0.48120 | [0.47766, 0.48475] | 0.48040 | yes |
| 8 | 0.74447 | [0.74247, 0.74648] | 0.74421 | yes |
| 9 | 0.88121 | [0.87981, 0.88261] | 0.88113 | yes |
| 10 | 0.94810 | [0.94726, 0.94895] | 0.94799 | yes |
| 11 | 0.97850 | [0.97797, 0.97903] | 0.97861 | yes |
| 12 | 0.99168 | [0.99138, 0.99197] | 0.99173 | yes |

Validation data: `results/csv/erlang_validation.csv`. Parameters: arrival rate 2 calls/minute, mean service 180 seconds, wait target 30 seconds.
