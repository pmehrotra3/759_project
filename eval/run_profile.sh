#!/usr/bin/env bash
# Slurm job: profile both agents, phase by phase, on one Euler GPU.
# Submit from the project root with:  sbatch eval/run_profile.sh
# Extra options after the script name are passed on to both train.py scripts, for example:
#   sbatch eval/run_profile.sh --board-size 12
#
# Three short runs (4 minutes each), each in its own sub-folder of runs/profile_<job>/:
#   warpzero        WarpZero with the speed-up switches on (--amp --graph --overlap), as in the real runs
#   warpzero_plain  the same with every switch off, to see what the switches change
#   alphazero       AlphaZero, 512 games and 32 simulations per move, as in the real runs
# Each sub-folder gets profile.csv (every phase of every step) and trace.json (a full trace of
# 3 steps, to open at https://ui.perfetto.dev), and job.out ends with each run's summary table.
# The job's results.html puts the three side by side.

# Name shown in the queue
#SBATCH --job-name=profile
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# Eight CPU cores: AlphaZero's search trees are shared between them with OpenMP
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 25 minutes
#SBATCH --time=00:25:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/profile_%j.out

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
RUN="runs/profile_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/profile_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Print which GPU we got
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Build the game environment library and the search library
make -C interface libothello_env.so
make -C alphazero libaz.so

# The profiler's options, the same for every run: phase times, plus a full trace of 3 steps
PROFILE="--profile --profile-trace 3"

# WarpZero as it was trained for the scoreboard (8x8 setting), with the speed-up switches on.
# No strength checks: they are not training, and they would only add a spike to the profile.
"$PY" -u tdzero/train.py --games 4096 --rollout 8 --minibatches 16 --epochs 2 --lr 3e-4 \
    --lr-decay --past-frac 0.2 --updates 100000 --eval-every 0 --time-limit 4 \
    --amp --graph --overlap $PROFILE --out "$RUN/warpzero" "$@"

# The same with every speed-up switch off
"$PY" -u tdzero/train.py --games 4096 --rollout 8 --minibatches 16 --epochs 2 --lr 3e-4 \
    --lr-decay --past-frac 0.2 --updates 100000 --eval-every 0 --time-limit 4 \
    $PROFILE --out "$RUN/warpzero_plain" "$@"

# AlphaZero as it was trained (512 games, 32 simulations), with strength checks pushed past the end
"$PY" -u alphazero/train.py --games 512 --sims 32 --time-limit 4 --eval-every 100000 \
    $PROFILE --out "$RUN/alphazero" "$@"

# Draw the three side by side (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
