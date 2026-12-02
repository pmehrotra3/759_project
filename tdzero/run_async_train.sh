#!/usr/bin/env bash
# Slurm job: one 30-minute asynchronous WarpZero training run (tdzero/train_async.py)
# with the learner on GPU 0 and one actor on GPU 1, the staleness-limited setting from
# the README. Submit from the project root with:
#   sbatch tdzero/run_async_train.sh [extra options for train_async.py]
# For example, three actors on four GPUs:
#   sbatch --gres=gpu:4 tdzero/run_async_train.sh --actor-gpus 1,2,3

# Name shown in the queue
#SBATCH --job-name=tdzero_async_train
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Two GPUs: one learner and one actor
#SBATCH --gres=gpu:2
# Eight CPU cores: each actor process and the learner use a few
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 40 minutes
#SBATCH --time=00:40:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/async_train_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/async_train_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/async_train_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# Train for 30 minutes on 12 x 12: 512 positions per step, drop rollouts more than 4 versions old,
# retire a rollout once each position was used twice; later options in "$@" override these
"$PY" -u tdzero/train_async.py --board-size 12 --learner-gpu 0 --actor-gpus 1 --minibatch 512 \
    --max-lag 4 --max-reuse 2 --lr-decay --amp --time-limit 30 \
    --out "$RUN" "$@"
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
