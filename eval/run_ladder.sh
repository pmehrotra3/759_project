#!/usr/bin/env bash
# Slurm job: the Edax ladder for the checkpoints of one or more runs.
#   sbatch eval/run_ladder.sh runs/tdzero_12345
#   sbatch eval/run_ladder.sh runs/alphazero_67890 --sims 32
# Everything after the script name is passed on to edax_ladder.py.
# CPU only: Edax is a CPU program and the network is small, so no GPU is taken.

#SBATCH --job-name=edax_ladder
#SBATCH --partition=instruction
# One core per concurrent Edax game (20), plus a few for our side.
#SBATCH --cpus-per-task=24
#SBATCH --time=00:44:00
#SBATCH --output=runs/ladder_%j.out

set -e
PY="$HOME/envs/warpzero/bin/python"
cd "$SLURM_SUBMIT_DIR"
RUN="runs/ladder_$SLURM_JOB_ID"
mkdir -p "$RUN"
# Move the Slurm log into the job folder when the job ends.
trap 'mv -f "runs/ladder_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# CUDA is only needed to build the environment library.
module load nvidia/cuda/13.0.0
make -C interface libothello_env.so
make -C alphazero libaz.so
# Leave most cores to the Edax processes.
export OMP_NUM_THREADS=4
"$PY" -u eval/edax_ladder.py "$@" --device cpu --out "$RUN/ladder.csv"
