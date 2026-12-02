#!/usr/bin/env bash
# Slurm job: build Edax (once) and play a trained network against it at a few strengths.
# Submit from the project root with:  sbatch eval/run_edax.sh runs/tdzero_12345/latest.pt

# Name shown in the queue
#SBATCH --job-name=othello_edax
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU (for the network)
#SBATCH --gres=gpu:1
# Two CPU cores: one for Edax, one for Python
#SBATCH --cpus-per-task=2
# Stop the job if it runs longer than 20 minutes
#SBATCH --time=00:20:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/edax_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Where Edax lives
EDAX_DIR="$HOME/tools/edax-reversi"
# Download Edax if it is not there yet (it comes with its evaluation weights in bin/data/eval.dat)
[ -d "$EDAX_DIR" ] || git clone -q --depth 1 https://github.com/abulmo/edax-reversi "$EDAX_DIR"
# Build Edax if it has not been built yet (x86-64-v3 = any recent 64-bit Intel/AMD processor)
[ -x "$EDAX_DIR/bin/lEdax-x86-64-v3" ] || make -C "$EDAX_DIR/src" build ARCH=x86-64-v3 CC=gcc OS=linux
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/edax_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/edax_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# One shown game, so the output proves the square names are translated correctly
"$PY" -u eval/edax.py "$1" --level 1 --games 1 --show
# Matches at increasing Edax strength (level = how many moves ahead Edax searches)
for level in 1 2 4; do
    # 20 games per level, colours alternate, 4 random opening moves per game
    "$PY" -u eval/edax.py "$1" --level $level --games 20 | tail -1
done
