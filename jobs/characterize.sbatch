#!/bin/bash
#SBATCH --job-name=ospc-characterize
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/%x-%j.out

# Workload characterization of the full-size sequential baseline.
# 2 Slurm CPUs = 1 physical core (2 hardware threads), since the baseline is single-threaded.
#
# Submit from the project root:   sbatch jobs/characterize.sbatch
# Quick test with a smaller size: sbatch --export=ALL,REPS=20,CALLS=20000 --time=00:10:00 jobs/characterize.sbatch

set -euo pipefail

: "${SLURM_SUBMIT_DIR:?Submit this job from the project root with sbatch}"
cd "$SLURM_SUBMIT_DIR"
source "${OSPC_VENV:-$HOME/venv}/bin/activate"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPS=${REPS:-2400}      # full size: same workload as the strong-scaling runs
CALLS=${CALLS:-300000}
JOB=${SLURM_JOB_ID:-local}
OUT=results/characterization
mkdir -p "$OUT"

BASELINE=(python -u runs/profile_baseline.py --no-profile --replications "$REPS" --calls "$CALLS")

{
    echo "job: $JOB  host: $(hostname)  date: $(date --iso-8601=seconds)"
    echo "cpus: ${SLURM_CPUS_PER_TASK:-unknown}  workload: $REPS replications x $CALLS calls"
    lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core|Socket\(s\)' || true
    echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg)"
} | tee "$OUT/node_$JOB.txt"

echo "--- 1/3 /usr/bin/time -v (user, system, elapsed time, peak memory) ---"
/usr/bin/time -v -o "$OUT/time_v_$JOB.txt" "${BASELINE[@]}" | tee "$OUT/baseline_output_$JOB.txt"
grep -E "User time|System time|Percent of CPU|Elapsed|Maximum resident|Voluntary|Involuntary|File system" \
    "$OUT/time_v_$JOB.txt"

echo "--- 2/3 strace -c -f (system call counts) ---"
if strace -c -f -o "$OUT/strace_c_$JOB.txt" "${BASELINE[@]}" > /dev/null; then
    head -25 "$OUT/strace_c_$JOB.txt"
else
    echo "WARNING: strace failed (it may not be allowed on this node)" | tee "$OUT/strace_c_$JOB.txt"
fi

echo "--- 3/3 cProfile on a medium run ---"
python -u runs/profile_baseline.py --tag "$JOB"

echo "--- sacct (steps finished so far; run again after the job ends for the full record) ---"
sacct -j "$JOB" --format=JobID,JobName,State,Elapsed,TotalCPU,CPUTime,MaxRSS,ReqMem \
    | tee "$OUT/sacct_during_$JOB.txt" || true

echo
echo "When the job has finished, save the final accounting with:"
echo "  sacct -j $JOB --format=JobID,JobName,State,Elapsed,TotalCPU,CPUTime,MaxRSS,ReqMem > $OUT/sacct_$JOB.txt"
echo "end: $(date --iso-8601=seconds)"
