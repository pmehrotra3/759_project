#!/usr/bin/env bash
# Slurm job: test the TD targets, then run a short WarpZero training run on an Euler GPU.
# Submit from the project root with:  sbatch tdzero/run_train.sh
# Extra options after the script name are passed on to train.py, for example:
#   sbatch tdzero/run_train.sh --updates 1000 --resume runs/tdzero/latest.pt

# Name shown in the queue
#SBATCH --job-name=tdzero_train
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# Two CPU cores: the work happens on the GPU, PyTorch likes a spare core
#SBATCH --cpus-per-task=2
# Stop the job if it runs longer than 40 minutes
#SBATCH --time=00:40:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/train_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/train_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/train_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Print which GPU and driver we got
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Build the environment library that Python loads
make -C interface libothello_env.so
# First make sure the 3-step TD targets are right
"$PY" tdzero/test_targets.py
# Then train with the single-GPU speed-ups on: 4096 games side by side, stopping cleanly before the job's time limit.
# -u makes Python print each line immediately, so progress can be followed in the output file.
"$PY" -u tdzero/train.py --games 4096 --rollout 8 --updates 600 --eval-every 100 --amp --graph --overlap \
    --out "$RUN" --time-limit 30 "$@"
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
