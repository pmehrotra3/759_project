#!/usr/bin/env bash
# Slurm job: measure each training speed-up switch by itself, then all together.
# Every run does the same 40 updates of 4096 games; only the switches change.
# Submit from the project root:  sbatch tdzero/run_speedups.sh

# The instruction partition allows at most 45 minutes per job. Two GPUs so the
# multi-GPU switch can be measured.
#SBATCH --job-name=tdzero_speed
#SBATCH --partition=instruction
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=runs/speedups_%j.out

set -e -o pipefail
# Same CUDA major version as the PyTorch build.
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/speedups_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the run folder when the job ends.
trap 'mv -f "runs/speedups_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=index,name,memory.total --format=csv
make -C interface libothello_env.so

# run LABEL [train.py options]: 40 updates, no strength checks, summary lines only.
# Options given later win, so a caller can still ask for more updates or evals.
run() {
    label="$1"
    shift
    "$PY" -u tdzero/train.py --updates 40 --eval-every 0 --out "$RUN/$label" "$@" \
        | grep -E "average speed|Error|error|update    40|vs random" \
        | sed "s/^/${label}: /"
}

run baseline
run amp --amp
run graph --graph
run overlap --overlap
run amp_graph --amp --graph
run amp_graph_overlap --amp --graph --overlap
run two_gpus --gpus 2
run two_gpus_all --gpus 2 --amp --graph --overlap
# Last, check that two GPUs still learn and not just run fast.
run two_gpus_learn --gpus 2 --amp --graph --overlap --updates 300 --eval-every 100
# Graphs for this job; a failure here must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
echo "SPEEDUP RUNS DONE"
