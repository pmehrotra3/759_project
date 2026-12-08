#!/usr/bin/env bash
# Slurm job: build and run the GPU game runner on Euler.
# Submit from the project root with:  sbatch interface/run_games.sh

#SBATCH --job-name=othello_gpu
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=runs/run_games_%j.out

set -e
module load nvidia/cuda/13.0.0
cd "$SLURM_SUBMIT_DIR/interface"

# Everything the job produces goes into its own folder; the Slurm log is moved there at exit.
RUN="$SLURM_SUBMIT_DIR/runs/run_games_$SLURM_JOB_ID"
mkdir -p "$RUN"
trap 'mv -f "$SLURM_SUBMIT_DIR/runs/run_games_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# 1,000,000 games, 256 threads per block, 100,000 of them replayed on the CPU
make run_games
./run_games 1000000 256 100000
