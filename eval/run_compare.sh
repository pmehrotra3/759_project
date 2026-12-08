#!/usr/bin/env bash
# Slurm job: the WarpZero vs AlphaZero comparison.
#   sbatch eval/run_compare.sh runs/tdzero_12345 runs/alphazero_67890
# Both runs should have trained for the same wall-clock time; both lengths are printed.

#SBATCH --job-name=othello_compare
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
# AlphaZero's search trees are shared across these cores with OpenMP.
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=runs/compare_%j.out

set -e
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$SLURM_SUBMIT_DIR"
RUN="runs/compare_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the job folder when the job ends.
trap 'mv -f "runs/compare_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
make -C alphazero libaz.so
TD="$1"
AZ="$2"
# Column 2 of the last log row is seconds trained.
echo "WarpZero training time: $(tail -1 "$TD/log.csv" | cut -d, -f2) s"
echo "AlphaZero training time: $(tail -1 "$AZ/log.csv" | cut -d, -f2) s"

# 1. One shared Elo pool: random (fixed at 0) plus 10 checkpoints of each run,
#    networks only, 200 games per pairing. Both Elo tables and both training
#    logs are copied into this job's folder so report.py draws them on shared axes.
"$PY" -u eval/rate_checkpoints.py "$TD" "$AZ" --games 200 --max-checkpoints 10
cp "$TD/elo.csv" "$RUN/elo_$(basename "$TD").csv"
cp "$AZ/elo.csv" "$RUN/elo_$(basename "$AZ").csv"
cp "$TD/log.csv" "$RUN/log_$(basename "$TD").csv"
cp "$AZ/log.csv" "$RUN/log_$(basename "$AZ").csv"
# Redraw each run's own page, now with Elo. A report failure must not fail the job.
"$PY" eval/report.py "$TD" || echo "report failed"
"$PY" eval/report.py "$AZ" || echo "report failed"

# 2-4. Final networks head to head: no search, then AlphaZero with its usual
#      32-simulation search, then both sides searching. One row each in head_to_head.csv.
H2H="--csv $RUN/head_to_head.csv"
"$PY" -u eval/head_to_head.py "$TD/latest.pt" "$AZ/latest.pt" --games 1000 \
    $H2H --label "networks only"
"$PY" -u eval/head_to_head.py "$TD/latest.pt" "$AZ/latest.pt" --games 200 --sims-b 32 \
    $H2H --label "vs AlphaZero + search"
"$PY" -u eval/head_to_head.py "$TD/latest.pt" "$AZ/latest.pt" --games 200 --sims-a 32 --sims-b 32 \
    $H2H --label "both searching"

"$PY" eval/report.py "$RUN" || echo "report failed"
echo "COMPARISON DONE"
