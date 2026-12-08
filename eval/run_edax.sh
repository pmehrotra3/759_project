#!/usr/bin/env bash
# Slurm job: build Edax (once) and play a trained network against it at a few levels.
#   sbatch eval/run_edax.sh runs/tdzero_12345/latest.pt

#SBATCH --job-name=othello_edax
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
# One core for Edax, one for Python.
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=runs/edax_%j.out

set -e
module load nvidia/cuda/13.0.0
PY="$HOME/envs/warpzero/bin/python"
EDAX_DIR="$HOME/tools/edax-reversi"
# Clone and build Edax if it is not there yet. The repo ships its evaluation
# weights (bin/data/eval.dat); x86-64-v3 covers any recent Intel/AMD CPU.
[ -d "$EDAX_DIR" ] || git clone -q --depth 1 https://github.com/abulmo/edax-reversi "$EDAX_DIR"
[ -x "$EDAX_DIR/bin/lEdax-x86-64-v3" ] || make -C "$EDAX_DIR/src" build ARCH=x86-64-v3 CC=gcc OS=linux
cd "$SLURM_SUBMIT_DIR"
RUN="runs/edax_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the job folder when the job ends.
trap 'mv -f "runs/edax_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
make -C interface libothello_env.so
# One shown game first, as proof that the square names are translated correctly.
"$PY" -u eval/edax.py "$1" --level 1 --games 1 --show
# Then 20 games per level (colours alternate, 4 random opening plies), summary line only.
for level in 1 2 4; do
    "$PY" -u eval/edax.py "$1" --level $level --games 20 | tail -1
done
