#!/usr/bin/env bash
# Slurm job: rate every checkpoint of a training run with Elo.
# Submit from the project root with:  sbatch eval/run_eval.sh runs/tdzero_12345
# The run folder is the one argument; elo.csv is written into it.

# Name shown in the queue
#SBATCH --job-name=othello_eval
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# Two CPU cores: the work happens on the GPU, PyTorch likes a spare core
#SBATCH --cpus-per-task=2
# Stop the job if it runs longer than 20 minutes
#SBATCH --time=00:20:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/eval_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/eval_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/eval_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# First check the Elo maths on results with a known answer
"$PY" eval/elo.py
# Print the compute-counting convention, so the numbers in the table can be traced
"$PY" eval/flops.py
# Then play the round robin and write elo.csv into the run folder
"$PY" -u eval/rate_checkpoints.py "$1" --games 1000
# Redraw that run's graph page, which now has the Elo curves too (a failure here must not fail the job)
"$PY" eval/report.py "$1" || echo "report failed"
