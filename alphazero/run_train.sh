#!/usr/bin/env bash
# Slurm job: test the AlphaZero search, then train the AlphaZero baseline on an Euler GPU.
# Submit from the project root with:  sbatch alphazero/run_train.sh
# Extra options after the script name are passed on to train.py, for example:
#   sbatch alphazero/run_train.sh --sims 64 --resume runs/alphazero_12345/latest.pt
# With the search trees on the GPU as well (az_gpu.cu, 8x8 only):
#   sbatch alphazero/run_train.sh --gpu-search

# Name shown in the queue
#SBATCH --job-name=alphazero_train
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU (for the network)
#SBATCH --gres=gpu:1
# Eight CPU cores: the search trees are shared between them with OpenMP
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 42 minutes
#SBATCH --time=00:42:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/az_train_%j.out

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
RUN="runs/az_train_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/az_train_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT

# Print which GPU we got
nvidia-smi --query-gpu=name,memory.total --format=csv

# Build the game environment library
make -C interface libothello_env.so
# Build the search library and the single-game test
make -C alphazero libaz.so test_mcts

# Jeffrey's single-game search test (fake network)
./alphazero/test_mcts | tail -3
# The batched search against an exact endgame solver
"$PY" -u alphazero/test_az.py

# With --gpu-search: build the GPU search for this GPU and check it before training with it
if [[ " $* " == *" --gpu-search "* ]]; then
    # Compile the kernels for the GPU this job is running on
    make -C alphazero libaz_gpu.so ARCH=native
    # The GPU search against the CPU search and the exact endgame solver
    "$PY" -u alphazero/test_az_gpu.py
fi

# Train for 30 minutes: 512 games, 32 simulations per move, a strength check every minute
"$PY" -u alphazero/train.py --games 512 --sims 32 --time-limit 30 --eval-every 60 \
    --out "$RUN" "$@"

# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
