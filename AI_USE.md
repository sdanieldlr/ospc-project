# Generative AI Use Acknowledgement

This document records the generative-AI assistance used during the project. Each team member is responsible for accurately describing the tools they used, the work they used them for, and the changes they made after reviewing the suggestions. Complete the entries from the corresponding pull-request notes before final submission.

## Team practices and accountability

- AI assistance is disclosed by the person who used it; tools are not attributed to a member unless that member confirms the use.
- The contributor remains responsible for understanding, reviewing, testing, and integrating submitted code and documentation.
- Where AI-generated or AI-suggested code was used, describe the checks performed (for example, pytest, sequential-equivalence tests, or cluster execution) and any corrections made.
- Do not claim that a test or benchmark passed unless there is a corresponding local test result, Slurm record, or other evidence.
- GitHub Copilot co-authorship is listed only for commits that contain a verified `Co-authored-by: Copilot` trailer. Inline suggestions alone do not establish a co-authored commit.

## Individual summaries

Each member should complete the entry under their name with 3–5 sentences. Include the AI product, the task, what you reviewed or corrected, and how the work was validated. If you did not use an AI tool, state that explicitly.

### Leyre Agudo

Claude (Anthropic) was used to explain the project, review my tests and validation script, and draft the missing pieces: the fast Erlang C pytest, the Cython and command-line equivalence tests, the importable validation helper in `runs/erlang_validation.py`, and my report section. I reviewed the generated code, fixed an import-path problem so that `python runs/erlang_validation.py` works from the project root, and stopped the script from overwriting my hand-written report. Correctness was validated with `python -m pytest -q` (68 tests passed on the cluster), and the validation results come from Slurm job 44031, completed with exit code 0:0.

### Sergio de los Reyes

Claude Code (Anthropic) was used to write the Cython kernel (`src/sim_cython.pyx`), the build script (`setup.py`), the Cython runner (`src/parallel_cython.py`), its tests (`tests/test_cython.py`), the staffing search (`runs/staffing.py`) and its Slurm job (`jobs/staffing.sbatch`); it was also used to explain the code, guide the Git and Slurm workflow, interpret the benchmark results and draft my report section. GitHub Copilot was used on 15 November to set up the repository's starter structure and to fix the first version of the sequential baseline, the call-data generation and the first regression tests; it is listed as co-author of commits `b9a4561`, `d3e24cc` and `51ea1d9`. I reviewed the generated code, added explanatory comments throughout, and corrected a comment that misstated the 30-second rule. A first cluster run used a workload (64 × 20,000 calls) that did not match the team's benchmarks and was too small to show scaling; it was identified and rerun with the team workload (2,400 × 300,000 calls). Correctness was validated with `python -m pytest -q` (exact match with the sequential reference and the process pool), and all reported measurements come from Slurm jobs 43255, 43256 and 43260, each completed with exit code `0:0`.

### Nadia Gherab

Claude (Anthropic) was used to write the upgraded benchmark script (`runs/benchmark.py`: `--version`, `--chunksize` and `--batch-size`, the common CSV columns and the overhead mode), to guide the Git, GitHub and Slurm workflow on the cluster, to help interpret the scaling results and to draft my report section. I ran every command myself on the IE cluster, checked the CSV columns against the common rules, and corrected setup problems along the way (activating the virtual environment, setting my Git author identity, and creating a GitHub token with the missing repo scope). I checked each number in my report section against the CSV files and fixed three wording errors in the first draft. The measurements come from Slurm jobs 41989 (pool strong and weak scaling) and 43584 (overhead); every run in job 41989 matched the sequential reference with no mismatch warnings in the log, and the memory figure comes from `results/logs/sacct_41989.txt`.

### David Villegas

I used Claude (Anthropic) to write my code (`src/parallel_numpy.py`, `runs/profile_baseline.py`, `jobs/characterize.sbatch`), set up the cluster runs, draft my report section, and guide me through Git and Slurm. I went through all of it with Claude's explanations until I understood it, and double-checked it against the course slides where they covered the topic. I verified every result on the IE cluster: NumPy matches the process pool's results, and all my jobs (42735, 42758–42761, 43338, 43465–43466) reported 0 correctness warnings. After review, I replaced an estimated runtime with measured runs and used job 43528 as the main full-workload comparison.

### Harutyun Yeranyan

ChatGPT (OpenAI) was used to assist with the multiprocessing implementation, configurable chunk sizes, worker diagnostics, Slurm experiment scripts, debugging, results interpretation, and report preparation. I reviewed the suggested code against the existing simulation interfaces and corrected implementation and integration issues, including CSV line endings and replacing pandas-dependent analysis with Python standard-library functions. I executed and verified the experiments on the IE cluster, completing 35 runtime measurements and 35 independent diagnostic measurements in Slurm jobs 41972 and 41985. I also independently validated the Cython implementation and staffing search against the sequential reference and confirmed that all 58 integration tests passed.

ChatGPT also assisted with the supplementary full-workload NumPy benchmark. I executed Slurm job 43528, verified all ten measurements against the sequential reference, and corrected the CSV line endings before committing the results.

ChatGPT also assisted with the final integration corrections. I separated NumPy measurements by Slurm job ID, corrected the overhead error-bar calculation, regenerated the analysis figures and summary tables, and corrected documentation inconsistencies. I rebuilt the Cython extension and verified that all 58 tests passed.

ChatGPT also assisted with the full NumPy scaling script and results interpretation. I executed jobs 44028 and 44030 and verified all 70 measurements against sequential references without changing the NumPy implementation.

ChatGPT also assisted with the final environment configuration and reproducibility documentation. I created a fresh clone and virtual environment, recorded dependency versions, and executed Slurm job 45195, which passed all 68 tests and completed smoke runs for all three implementations.

ChatGPT also assisted with the supplementary Erlang C validation run. I reproduced the existing validation experiment in Slurm job 46767, confirmed successful completion and verified that all numerical results matched the original CSV exactly. I archived the new execution log and Slurm accounting records for jobs 44031 and 46767 without changing the original validation results.

### Jason Zhao

ChatGPT was used to help implement and explain Erlang C analytical metrics and tests, review and refine the Slurm benchmark and smoke-test scripts, troubleshoot Git and cluster workflows, inspect benchmark CSVs, improve the analysis pipeline, and draft project documentation and the report section. I reviewed the suggestions against the repository's existing interfaces and the team's common requirements, and corrected issues including legacy CSV detection, weak-scaling efficiency, exclusion of smoke/validation runs from performance summaries, and CSV line endings. I ran the project tests and analysis on the IE cluster; the recorded smoke job (42271) passed 58 tests and exercised the process-pool, NumPy, and Cython paths, and benchmark-wrapper validation job 42289 completed with exit code `0:0`. Full-scale NumPy/Cython runs and parameter-sweep/overhead experiments were not claimed as completed at the time of this entry.

_If Claude, GitHub Copilot, or another assistant was also used by Jason, add it here only after confirming the product and describing its actual contribution._

## Verified GitHub Copilot co-authored commits

Run the following command from the repository root and include only returned commits whose body contains the exact Copilot co-author trailer:

```bash
git log --all --format='%h %s%n%b' --grep='Co-authored-by: Copilot'
```

Add the verified short hash and subject for each matching commit. If no commits are returned, write: `No GitHub Copilot co-authored commits were found in the repository history checked.`

Correction (15 December 2026): an earlier version of this section searched for the wrong trailer text and stated that no Copilot co-authored commits were found. The following commits, all by Sergio de los Reyes on 15 November 2026, carry a `Co-authored-by: Copilot` trailer:

- `b9a4561` Add project starter structure
- `d3e24cc` Fix baseline simulation and data workflow
- `51ea1d9` Merge remote project history

---

_Last updated: 15 December 2026. All six individual AI-use entries are present._
