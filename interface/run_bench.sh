#!/usr/bin/env bash
# Slurm job: measure CUDA graphs, OpenMP and multi-GPU on the game environment.
# Submit from the project root with:  sbatch interface/run_bench.sh

# Name shown in the queue
#SBATCH --job-name=othello_bench
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for two GPUs, so the multi-GPU part has something to compare
#SBATCH --gres=gpu:2
# Eight CPU cores, for the OpenMP part
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 10 minutes
#SBATCH --time=00:10:00
# Write everything the job prints into results/, named with the job number
#SBATCH --output=results/bench_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler
module load nvidia/cuda/13.0.0
# Go to the folder with the code (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR/interface"
# Print which GPUs we got
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# Let OpenMP use every CPU core the job was given
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Compile the benchmark and the environment test (the test makes sure the refactor broke nothing)
make bench_throughput test_env
# The environment test: GPU and CPU must still agree after every step
./test_env
# The benchmark itself
./bench_throughput
