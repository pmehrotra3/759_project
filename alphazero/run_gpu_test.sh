#!/usr/bin/env bash
# Slurm job: build and test the GPU AlphaZero search (az_gpu.cu) on an Euler GPU.
# Submit from the project root with:  sbatch alphazero/run_gpu_test.sh
# Read the result with:               tail -30 runs/az_gpu_test_<jobid>.out
# It must end with ALL CHECKS PASSED.

# Name shown in the queue
#SBATCH --job-name=az_gpu_test
# The class partition
#SBATCH --partition=instruction
# One GPU: the kernels and the network run on it
#SBATCH --gres=gpu:1
# The CPU search is the reference the GPU search is compared with, so give it its OpenMP threads
#SBATCH --cpus-per-task=8
# The test takes a few minutes
#SBATCH --time=00:15:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/az_gpu_test_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Let OpenMP use every CPU core the job was given
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/az_gpu_test_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/az_gpu_test_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT

# Print which GPU we got
nvidia-smi --query-gpu=name,memory.total --format=csv

# Build the game environment library
make -C interface libothello_env.so
# Build the CPU search (the reference) and the single-game test
make -C alphazero libaz.so test_mcts
# Build the GPU search; ARCH=native compiles the kernels for the GPU this job is running on
make -C alphazero libaz_gpu.so ARCH=native

# Jeffrey's single-game search test (fake network, CPU)
./alphazero/test_mcts | tail -3
# The GPU search against the CPU search and the exact endgame solver
"$PY" -u alphazero/test_az_gpu.py
