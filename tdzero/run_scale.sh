#!/usr/bin/env bash
# Slurm job: how the improved WarpZero recipe scales with GPUs.
# The same short run (12 x 12 board, 16 small steps x 2 passes) on 1, 2 and 4 GPUs.
# Each GPU plays its own 4,096 games; by default gradients are averaged through the
# CPU at every optimizer step and every GPU gets the same weights (--sync step).
# Submit from the project root:  sbatch tdzero/run_scale.sh [extra train.py options, e.g. --sync update]

# The instruction partition allows at most 45 minutes per job.
#SBATCH --job-name=tdzero_scale
#SBATCH --partition=instruction
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=runs/scale_%j.out

set -e -o pipefail
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/scale_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/scale_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=index,name --format=csv
make -C interface libothello_env.so
# 8 minutes of training per GPU count; --updates is just a large cap.
for G in 1 2 4; do
    "$PY" -u tdzero/train.py --board-size 12 --minibatches 16 --epochs 2 --lr 3e-4 \
        --amp --graph --overlap --gpus $G --updates 100000 --time-limit 8 --eval-every 0 \
        --out "$RUN/g$G" "$@" \
        | grep -E "games x|optimizer steps|done:|average speed|Error|error" \
        | tail -4 | sed "s/^/$G GPU: /"
done
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
echo "SCALING DONE"
