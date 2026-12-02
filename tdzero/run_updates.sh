#!/usr/bin/env bash
# Slurm job: how many optimizer updates per second each setting gets (update volume).
# The 12 x 12 recipe (8-move lookahead + stability) for 6 minutes per setting, one GPU.
# Submit from the project root with:  sbatch tdzero/run_updates.sh

# Name shown in the queue
#SBATCH --job-name=tdzero_updates
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# One GPU: these settings compete for speed on the same hardware
#SBATCH --gres=gpu:1
# Four CPU cores: PyTorch's compiler uses a few while it builds kernels
#SBATCH --cpus-per-task=4
# Stop the job if it runs longer than 44 minutes
#SBATCH --time=00:44:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/updates_%j.out

# Stop at the first command that fails, also inside a pipe
set -e -o pipefail
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/updates_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/updates_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# The recipe every setting starts from: the 12 x 12 board, 8-move lookahead and the stability options...
BASE="--board-size 12 --epochs 2 --lr 3e-4 --n-step 8 --lam 0.9 --lr-decay --past-frac 0.2"
# ...with all the speed-ups on, 6 minutes of training and no strength checks
BASE="$BASE --amp --graph --overlap --updates 100000 --time-limit 6 --eval-every 0"

# Run one setting and print its speed lines, labelled
run() {
    # The first argument is the label
    label="$1"
    # The rest are extra options
    shift
    # Train for 6 minutes and keep only the summary lines
    "$PY" -u tdzero/train.py $BASE --out "$RUN/$label" "$@" \
        | grep -E "average speed|optimizer steps:|Error|error" | sed "s/^/${label}: /"
}

# 16 minibatches (the current recipe)
run mb16 --minibatches 16
# twice as many smaller steps on the same data
run mb32 --minibatches 32
# four times as many smaller steps on the same data
run mb64 --minibatches 64
# the current recipe with the compiled network
run mb16c --minibatches 16 --compile
# many small steps with the compiled network
run mb64c --minibatches 64 --compile
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
# Reached only if no run crashed
echo "UPDATES DONE"
