#!/usr/bin/env bash
# Slurm job: how the improved WarpZero recipe scales with GPUs.
# The same short run (12 x 12 board, 16 small steps x 2 passes) on 1, 2 and 4 GPUs.
# Each GPU plays its own 4,096 games; at every optimizer step the GPUs' gradients are
# averaged through the CPU and every GPU gets the same new weights.
# Submit from the project root with:  sbatch tdzero/run_scale.sh [extra train.py options, e.g. --sync update]

# Name shown in the queue
#SBATCH --job-name=tdzero_scale
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for four GPUs
#SBATCH --gres=gpu:4
# Eight CPU cores: PyTorch uses a few helper threads per GPU
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 40 minutes
#SBATCH --time=00:40:00
# Write everything the job prints into results/, named with the job number
#SBATCH --output=results/scale_%j.out

# Stop at the first command that fails, also inside a pipe
set -e -o pipefail
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# Print which GPUs we got
nvidia-smi --query-gpu=index,name --format=csv
# Build the environment library that Python loads
make -C interface libothello_env.so
# The same run on 1, 2 and 4 GPUs, 8 minutes of training each
for G in 1 2 4; do
    "$PY" -u tdzero/train.py --board-size 12 --minibatches 16 --epochs 2 --lr 3e-4 \
        --amp --graph --overlap --gpus $G --updates 100000 --time-limit 8 --eval-every 0 \
        --out "results/scale_${SLURM_JOB_ID}_g$G" "$@" | grep -E "games x|optimizer steps|done:|average speed|Error|error" | tail -4 | sed "s/^/$G GPU: /"
done
echo "SCALING DONE"
