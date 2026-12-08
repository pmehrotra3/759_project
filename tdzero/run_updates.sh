#!/usr/bin/env bash
# Slurm job: optimizer steps per second for each minibatch setting (update volume).
# The 12 x 12 recipe (8-move lookahead + stability options), 6 minutes per setting, one GPU.
# Submit from the project root:  sbatch tdzero/run_updates.sh

# The instruction partition allows at most 45 minutes per job. Four cores because
# torch.compile uses a few while building kernels.
#SBATCH --job-name=tdzero_updates
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:44:00
#SBATCH --output=runs/updates_%j.out

set -e -o pipefail
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/updates_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/updates_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
BASE="--board-size 12 --epochs 2 --lr 3e-4 --n-step 8 --lam 0.9 --lr-decay --past-frac 0.2"
BASE="$BASE --amp --graph --overlap --updates 100000 --time-limit 6 --eval-every 0"

# run LABEL [train.py options]: one 6-minute setting, summary lines only.
run() {
    label="$1"
    shift
    "$PY" -u tdzero/train.py $BASE --out "$RUN/$label" "$@" \
        | grep -E "average speed|optimizer steps:|Error|error" | sed "s/^/${label}: /"
}

# mb16 is the current recipe; mb32/mb64 take more, smaller steps on the same data;
# the "c" variants add --compile.
run mb16 --minibatches 16
run mb32 --minibatches 32
run mb64 --minibatches 64
run mb16c --minibatches 16 --compile
run mb64c --minibatches 64 --compile
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
echo "UPDATES DONE"
