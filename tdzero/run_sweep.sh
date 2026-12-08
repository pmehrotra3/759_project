#!/usr/bin/env bash
# Slurm job: several short WarpZero runs back to back with different target settings.
# Submit from the project root with one "label=options" argument per run, e.g.
#   sbatch tdzero/run_sweep.sh "lam0=--lam 0" "lam05=--lam 0.5" "mean=--target mean"
# Every run gets MINUTES of training and the same speed-up switches; only $opts differ.

# The instruction partition allows at most 45 minutes per job.
#SBATCH --job-name=tdzero_sweep
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:42:00
#SBATCH --output=runs/sweep_%j.out

set -e
# 3 runs x 11 minutes plus start-up fits in the 42-minute job.
MINUTES=${MINUTES:-11}
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/sweep_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/sweep_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
# Check the target maths before spending GPU time on it.
"$PY" tdzero/test_targets.py | tail -1
for spec in "$@"; do
    label="${spec%%=*}"
    opts="${spec#*=}"
    echo "=== $label: $opts"
    "$PY" -u tdzero/train.py --games 4096 --rollout 8 --updates 100000 --eval-every 100 \
        --amp --graph --overlap --time-limit "$MINUTES" \
        --out "$RUN/$label" $opts | grep -E "vs random|done:|average speed|Traceback|Error"
done
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
echo "SWEEP DONE"
