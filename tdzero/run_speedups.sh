#!/usr/bin/env bash
# Slurm job: measure each training speed-up switch by itself, then all together.
# Submit from the project root with:  sbatch tdzero/run_speedups.sh
# Every run does the same 40 updates of 4096 games; only the switches change.

# Name shown in the queue
#SBATCH --job-name=tdzero_speed
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for two GPUs, so the multi-GPU switch can be measured
#SBATCH --gres=gpu:2
# Four CPU cores: PyTorch uses a few helper threads per GPU
#SBATCH --cpus-per-task=4
# Stop the job if it runs longer than 20 minutes
#SBATCH --time=00:20:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/speedups_%j.out

# Stop at the first command that fails, also when it fails inside a pipe
set -e -o pipefail
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/speedups_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/speedups_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Print which GPUs we got
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# Build the environment library that Python loads
make -C interface libothello_env.so

# Run one configuration and print its name and its average speed.
run() {
    # The first argument is the label
    label="$1"
    # The rest are the switches for train.py
    shift
    # Train for 40 updates with no strength checks, keeping only the summary lines
    # (options given later on the command line win, so a run can ask for more updates
    # or strength checks)
    "$PY" -u tdzero/train.py --updates 40 --eval-every 0 --out "$RUN/$label" "$@" \
        | grep -E "average speed|Error|error|update    40|vs random" \
        | sed "s/^/${label}: /"
}

# The reference: every switch off
run baseline
# 16-bit floats only
run amp --amp
# CUDA graph only
run graph --graph
# Overlapping streams only
run overlap --overlap
# Two of the single-GPU switches together
run amp_graph --amp --graph
# All three single-GPU switches together
run amp_graph_overlap --amp --graph --overlap
# Two GPUs with nothing else
run two_gpus --gpus 2
# Two GPUs with everything
run two_gpus_all --gpus 2 --amp --graph --overlap
# Finally make sure two GPUs still LEARN, not just run fast: a longer run with strength checks
run two_gpus_learn --gpus 2 --amp --graph --overlap --updates 300 --eval-every 100
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
# Reached only if no run crashed
echo "SPEEDUP RUNS DONE"
