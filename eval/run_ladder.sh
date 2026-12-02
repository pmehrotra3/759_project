#!/usr/bin/env bash
# Slurm job: the Edax ladder for the checkpoints of one or more runs.
# Submit from the project root, for example:
#   sbatch eval/run_ladder.sh runs/tdzero_12345
#   sbatch eval/run_ladder.sh runs/alphazero_67890 --sims 32
# Everything after the script name is passed on to edax_ladder.py.
# It runs on CPU cores only (Edax is a CPU program and our network is small),
# so it does not take one of the class's GPUs.

# Name shown in the queue
#SBATCH --job-name=edax_ladder
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# One CPU core per Edax game played at the same time (20 games), plus a few for our side
#SBATCH --cpus-per-task=24
# Stop the job if it runs longer than 44 minutes
#SBATCH --time=00:44:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/ladder_%j.out

# Stop at the first command that fails
set -e
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/ladder_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/ladder_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Load the CUDA compiler (only needed to build the environment library)
module load nvidia/cuda/13.0.0
# Build the environment library that Python loads
make -C interface libothello_env.so
# Build the AlphaZero search library (needed when --sims is passed)
make -C alphazero libaz.so
# Our side uses a few cores; the rest are left for the Edax programs
export OMP_NUM_THREADS=4
# Climb the ladder for every chosen checkpoint, writing a table named after the job
"$PY" -u eval/edax_ladder.py "$@" --device cpu --out "$RUN/ladder.csv"
