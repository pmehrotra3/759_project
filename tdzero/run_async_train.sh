#!/usr/bin/env bash
# Slurm job: one 30-minute asynchronous WarpZero run (tdzero/train_async.py), learner on
# GPU 0 and one actor on GPU 1, the staleness-limited setting from the README.
# Submit from the project root:  sbatch tdzero/run_async_train.sh [extra train_async.py options]
# Three actors on four GPUs:  sbatch --gres=gpu:4 tdzero/run_async_train.sh --actor-gpus 1,2,3

# The instruction partition allows at most 45 minutes per job.
#SBATCH --job-name=tdzero_async_train
#SBATCH --partition=instruction
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=runs/async_train_%j.out

set -e
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/async_train_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/async_train_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
# 12 x 12, 512 positions per step; drop rollouts more than 4 weight versions old and
# retire a rollout once each position was used twice. Later options in "$@" override.
"$PY" -u tdzero/train_async.py --board-size 12 --learner-gpu 0 --actor-gpus 1 --minibatch 512 \
    --max-lag 4 --max-reuse 2 --lr-decay --amp --time-limit 30 \
    --out "$RUN" "$@"
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
