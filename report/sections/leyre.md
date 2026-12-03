# Leyre — correctness and Erlang C validation

The Erlang C functions were tested against known reference values, the 80% staffing threshold, unstable queues, zero arrivals, and invalid inputs. Equivalence tests compare the process-pool and NumPy implementations with the sequential replication reference across worker counts and chunk/batch sizes. Run `python -m pytest -q` to execute the complete suite.

The analytical comparison uses the M/M/c assumptions: Poisson arrivals, exponential service, identical agents, and a steady-state queue. Each replication uses a child seed from `SeedSequence.spawn`; the first 10,000 of 200,000 calls are discarded as warm-up. Results below aggregate 20 independent replication-level service levels per staffing value. The 95% confidence intervals use the two-sided Student-t critical value for 19 degrees of freedom. The theoretical minimum staffing is 9; the first simulated mean meeting the 80% threshold is 9. Small differences are expected because the simulation is finite and the confidence interval reflects replication-to-replication sampling variation.

| Agents | Simulated service level | 95% CI across replications | Erlang C | Inside CI? |
|---:|---:|:---:|---:|:---:|
| 7 | 0.48120 | [0.47766, 0.48475] | 0.48040 | yes |
| 8 | 0.74447 | [0.74247, 0.74648] | 0.74421 | yes |
| 9 | 0.88121 | [0.87981, 0.88261] | 0.88113 | yes |
| 10 | 0.94810 | [0.94726, 0.94895] | 0.94799 | yes |
| 11 | 0.97850 | [0.97797, 0.97903] | 0.97861 | yes |
| 12 | 0.99168 | [0.99138, 0.99197] | 0.99173 | yes |

Validation data: `results/csv/erlang_validation.csv`. Parameters: arrival rate 2 calls/minute, mean service 180 seconds, and wait target 30 seconds.
