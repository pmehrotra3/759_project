#!/usr/bin/env bash
# Slurm job: build and run the GPU game runner on Euler.
# Submit from the project root with:  sbatch interface/run_games.sh

# Name shown in the queue
#SBATCH --job-name=othello_gpu
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# One CPU core is enough, the work happens on the GPU
#SBATCH --cpus-per-task=1
# Stop the job if it runs longer than 10 minutes
#SBATCH --time=00:10:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/run_games_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler (nvcc is not available until this is done)
module load nvidia/cuda/13.0.0
# Go to the folder with the code (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR/interface"
# This job's folder: everything it produces goes in here
RUN="$SLURM_SUBMIT_DIR/runs/run_games_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "$SLURM_SUBMIT_DIR/runs/run_games_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Print which GPU and driver we got
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Compile the program
make run_games
# Play 1,000,000 games with 256 threads per block and check 100,000 of them on the CPU
./run_games 1000000 256 100000
