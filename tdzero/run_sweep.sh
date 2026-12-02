#!/usr/bin/env bash
# Slurm job: several short WarpZero training runs one after another, each with
# different target settings, so the trade-offs between them can be compared.
# Submit from the project root with one argument per run, "label=options", e.g.:
#   sbatch tdzero/run_sweep.sh "lam0=--lam 0" "lam05=--lam 0.5" "mean=--target mean"
# Every run trains for the same number of minutes (MINUTES below) with the same
# speed-up switches, so only the target settings differ.

# Name shown in the queue
#SBATCH --job-name=tdzero_sweep
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# Two CPU cores: the work happens on the GPU, PyTorch likes a spare core
#SBATCH --cpus-per-task=2
# Stop the job if it runs longer than 42 minutes
#SBATCH --time=00:42:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/sweep_%j.out

# Stop at the first command that fails
set -e
# Training minutes per run (3 runs x 11 minutes, plus start-up, fits in the 42-minute job)
MINUTES=${MINUTES:-11}
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/sweep_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/sweep_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# Make sure the target maths is right before spending GPU time on it
"$PY" tdzero/test_targets.py | tail -1
# One training run per argument
for spec in "$@"; do
    # The part before "=" names the run
    label="${spec%%=*}"
    # The part after it is passed to train.py
    opts="${spec#*=}"
    # Show which run is starting
    echo "=== $label: $opts"
    # Same settings for every run apart from $opts; a strength check about every 100 updates
    "$PY" -u tdzero/train.py --games 4096 --rollout 8 --updates 100000 --eval-every 100 \
        --amp --graph --overlap --time-limit "$MINUTES" \
        --out "$RUN/$label" $opts | grep -E "vs random|done:|average speed|Traceback|Error"
done
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
# Reached only if no run crashed
echo "SWEEP DONE"
