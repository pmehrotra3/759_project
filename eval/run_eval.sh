#!/usr/bin/env bash
# Slurm job: Elo-rate every checkpoint of one training run.
#   sbatch eval/run_eval.sh runs/tdzero_12345
# elo.csv is written into the run folder.

#SBATCH --job-name=othello_eval
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=runs/eval_%j.out

set -e
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/eval_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the job folder when the job ends.
trap 'mv -f "runs/eval_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
# Self-test the Elo fit and print the FLOP convention so the table's numbers can be traced.
"$PY" eval/elo.py
"$PY" eval/flops.py
"$PY" -u eval/rate_checkpoints.py "$1" --games 1000
# Redraw the run's graph page, now with Elo. A report failure must not fail the job.
"$PY" eval/report.py "$1" || echo "report failed"
