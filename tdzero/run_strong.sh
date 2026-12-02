#!/usr/bin/env bash
# Slurm job: strong scaling. The same 4,096 games in total, split over 1, 2 and 4 GPUs,
# so each GPU finishes its part of a rollout sooner and updates come faster.
# Each GPU takes its own small steps; the weights are averaged once per update (local SGD).
# Submit from the project root with:  sbatch tdzero/run_strong.sh

# Name shown in the queue
#SBATCH --job-name=tdzero_strong
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Four GPUs
#SBATCH --gres=gpu:4
# Eight CPU cores: PyTorch uses a few helper threads per GPU
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 40 minutes
#SBATCH --time=00:40:00
# Write everything the job prints into runs/, named with the job number
# (moved into the job folder at the end)
#SBATCH --output=runs/strong_%j.out

# Stop at the first command that fails, also inside a pipe
set -e -o pipefail
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/strong_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/strong_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the environment library that Python loads
make -C interface libothello_env.so
# 1, 2 and 4 GPUs, always 4,096 games in total, 8 minutes each
for G in 1 2 4; do
    "$PY" -u tdzero/train.py --board-size 12 --minibatches 16 --epochs 2 --lr 3e-4 \
        --n-step 8 --lam 0.9 --lr-decay --past-frac 0.2 --amp --graph --overlap \
        --gpus $G --sync update --games $((4096 / G)) \
        --updates 100000 --time-limit 8 --eval-every 0 --out "$RUN/g$G" \
        | grep -E "average speed|optimizer steps:|Error|error" | sed "s/^/$G GPU: /"
done
# Draw the graphs of this job into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
# Reached only if no run crashed
echo "STRONG SCALING DONE"
