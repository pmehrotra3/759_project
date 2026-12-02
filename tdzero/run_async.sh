#!/usr/bin/env bash
# Slurm job: asynchronous WarpZero (tdzero/train_async.py) on four GPUs.
# Measures how many optimizer steps per second the learner gets when actors play
# non-stop on other GPUs, for 1, 2 and 4 GPUs, 8 minutes each (12 x 12 recipe).
# Submit from the project root with:
#   sbatch tdzero/run_async.sh [extra options for train_async.py]

# Name shown in the queue
#SBATCH --job-name=tdzero_async
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Four GPUs: one learner and up to three actors
#SBATCH --gres=gpu:4
# Eight CPU cores: each actor process and the learner use a few
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 40 minutes
#SBATCH --time=00:40:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/async_%j.out

# Stop at the first command that fails, also inside a pipe
set -e -o pipefail
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/async_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/async_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# The 12 x 12 recipe, 8 minutes per setting
BASE="--board-size 12 --lr-decay --amp --time-limit 8 --eval-every 100000"
# Run one setting, keeping only its summary lines, labelled
run() {
    # The first argument is the label
    label="$1"
    # The rest are options
    shift
    "$PY" -u tdzero/train_async.py $BASE --out "$RUN/$label" "$@" \
        | grep --line-buffered -E "steps/s|average speed|optimizer steps:|Error|error|Traceback" \
        | sed -u "s/^/${label}: /"
}
# 1 GPU: actor and learner share it
run g1 --learner-gpu 0 --actor-gpus 0 "$@"
# 2 GPUs: learner on one, actor on the other
run g2 --learner-gpu 0 --actor-gpus 1 "$@"
# 4 GPUs: learner on one, actors on three
run g4 --learner-gpu 0 --actor-gpus 1,2,3 "$@"
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
# Reached only if no run crashed
echo "ASYNC DONE"
