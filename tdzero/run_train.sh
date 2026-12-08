#!/usr/bin/env bash
# Slurm job: test the TD targets, then a short WarpZero training run on one Euler GPU.
# Submit from the project root:  sbatch tdzero/run_train.sh [extra train.py options]
# e.g.  sbatch tdzero/run_train.sh --updates 1000 --resume runs/tdzero/latest.pt

# The instruction partition allows at most 45 minutes per job.
#SBATCH --job-name=tdzero_train
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:40:00
#SBATCH --output=runs/train_%j.out

set -e
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/train_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/train_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
make -C interface libothello_env.so
"$PY" tdzero/test_targets.py
# -u: unbuffered, so progress shows in the .out file while the job runs.
# --time-limit 30 stops cleanly well before Slurm kills the job.
"$PY" -u tdzero/train.py --games 4096 --rollout 8 --updates 600 --eval-every 100 \
    --amp --graph --overlap --out "$RUN" --time-limit 30 "$@"
# Graphs for this run; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
