#!/usr/bin/env bash
# Slurm job: asynchronous WarpZero (tdzero/train_async.py) on four GPUs.
# Measures learner optimizer steps per second with actors playing non-stop on other
# GPUs, for 1, 2 and 4 GPUs, 8 minutes each (12 x 12 recipe).
# Submit from the project root:  sbatch tdzero/run_async.sh [extra train_async.py options]

# The instruction partition allows at most 45 minutes per job. Four GPUs: one
# learner and up to three actors; each process wants a couple of cores.
#SBATCH --job-name=tdzero_async
#SBATCH --partition=instruction
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=runs/async_%j.out

set -e -o pipefail
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/async_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/async_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
BASE="--board-size 12 --lr-decay --amp --time-limit 8 --eval-every 100000"
# run LABEL [train_async.py options]: one setting, summary lines only.
run() {
    label="$1"
    shift
    "$PY" -u tdzero/train_async.py $BASE --out "$RUN/$label" "$@" \
        | grep --line-buffered -E "steps/s|average speed|optimizer steps:|Error|error|Traceback" \
        | sed -u "s/^/${label}: /"
}
# g1: actor and learner share one GPU. g2: one actor on its own GPU. g4: three actors.
run g1 --learner-gpu 0 --actor-gpus 0 "$@"
run g2 --learner-gpu 0 --actor-gpus 1 "$@"
run g4 --learner-gpu 0 --actor-gpus 1,2,3 "$@"
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
echo "ASYNC DONE"
