#!/usr/bin/env bash
# Slurm job: strong scaling. The same 4,096 games in total split over 1, 2 and 4 GPUs,
# so each GPU finishes its share of a rollout sooner and updates come faster.
# --sync update: each GPU takes its own small steps, weights averaged once per update (local SGD).
# Submit from the project root:  sbatch tdzero/run_strong.sh

# The instruction partition allows at most 45 minutes per job.
#SBATCH --job-name=tdzero_strong
#SBATCH --partition=instruction
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=runs/strong_%j.out

set -e -o pipefail
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/strong_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/strong_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
# 8 minutes each; --games is split so the total stays 4,096.
for G in 1 2 4; do
    "$PY" -u tdzero/train.py --board-size 12 --minibatches 16 --epochs 2 --lr 3e-4 \
        --n-step 8 --lam 0.9 --lr-decay --past-frac 0.2 --amp --graph --overlap \
        --gpus $G --sync update --games $((4096 / G)) \
        --updates 100000 --time-limit 8 --eval-every 0 --out "$RUN/g$G" \
        | grep -E "average speed|optimizer steps:|Error|error" | sed "s/^/$G GPU: /"
done
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
echo "STRONG SCALING DONE"
