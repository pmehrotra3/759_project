#!/usr/bin/env bash
# Slurm job: profile both agents, phase by phase, on one Euler GPU.
#   sbatch eval/run_profile.sh [extra train.py options, e.g. --board-size 12]
#
# Three 4-minute runs, each in a sub-folder of runs/profile_<job>/:
#   warpzero        speed-up switches on (--amp --graph --overlap), as in the real runs
#   warpzero_plain  the same with every switch off
#   alphazero       512 games, 32 simulations per move, as in the real runs
# Each gets profile.csv (every phase of every step) and trace.json (3 full steps,
# open at https://ui.perfetto.dev). results.html puts the three side by side.

#SBATCH --job-name=profile
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
# AlphaZero's search trees are shared across these cores with OpenMP.
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --output=runs/profile_%j.out

set -e
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$SLURM_SUBMIT_DIR"
RUN="runs/profile_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the job folder when the job ends.
trap 'mv -f "runs/profile_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
make -C interface libothello_env.so
make -C alphazero libaz.so

PROFILE="--profile --profile-trace 3"

# Strength checks are off (--eval-every 0 / pushed past the end): they are not
# training and would only add a spike to the profile.
"$PY" -u tdzero/train.py --games 4096 --rollout 8 --minibatches 16 --epochs 2 --lr 3e-4 \
    --lr-decay --past-frac 0.2 --updates 100000 --eval-every 0 --time-limit 4 \
    --amp --graph --overlap $PROFILE --out "$RUN/warpzero" "$@"

"$PY" -u tdzero/train.py --games 4096 --rollout 8 --minibatches 16 --epochs 2 --lr 3e-4 \
    --lr-decay --past-frac 0.2 --updates 100000 --eval-every 0 --time-limit 4 \
    $PROFILE --out "$RUN/warpzero_plain" "$@"

"$PY" -u alphazero/train.py --games 512 --sims 32 --time-limit 4 --eval-every 100000 \
    $PROFILE --out "$RUN/alphazero" "$@"

# A report failure must not fail the job.
"$PY" eval/report.py "$RUN" || echo "report failed"
