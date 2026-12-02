#!/usr/bin/env bash
# Slurm job: the WarpZero vs AlphaZero comparison the proposal promises.
# Submit from the project root with:
#   sbatch eval/run_compare.sh runs/tdzero_12345 runs/alphazero_67890
# Both runs should have trained for the same wall-clock time (the script prints both lengths).

# Name shown in the queue
#SBATCH --job-name=othello_compare
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# Eight CPU cores: the AlphaZero search trees are shared between them with OpenMP
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 40 minutes
#SBATCH --time=00:40:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/compare_%j.out

# Stop at the first command that fails
set -e
# Load the CUDA compiler, same major version as the PyTorch build
module load nvidia/cuda/13.0.0
# The Python that has PyTorch installed
PY="$HOME/envs/warpzero/bin/python"
# Let OpenMP use every CPU core the job was given
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Go to the project root (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR"
# This job's folder: everything it produces goes in here
RUN="runs/compare_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "runs/compare_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Build the game environment library that Python loads
make -C interface libothello_env.so
# Build the AlphaZero search library
make -C alphazero libaz.so
# The first argument is the WarpZero (TD) run folder
TD="$1"
# The second argument is the AlphaZero run folder
AZ="$2"
# How long WarpZero trained, read from the last line of its log (column 2 = seconds)
echo "WarpZero training time: $(tail -1 "$TD/log.csv" | cut -d, -f2) s"
# The same for AlphaZero
echo "AlphaZero training time: $(tail -1 "$AZ/log.csv" | cut -d, -f2) s"

# 1. One shared Elo pool: random + 10 checkpoints of each run, networks only, 200 games per pair
"$PY" -u eval/rate_checkpoints.py "$TD" "$AZ" --games 200 --max-checkpoints 10
# Keep a copy of WarpZero's Elo table in this job's folder, named after the run, so the graph page can draw it
cp "$TD/elo.csv" "$RUN/elo_$(basename "$TD").csv"
# The same for AlphaZero's Elo table
cp "$AZ/elo.csv" "$RUN/elo_$(basename "$AZ").csv"
# Both training logs too, so the page can put the two agents' speed and losses on the same axes
cp "$TD/log.csv" "$RUN/log_$(basename "$TD").csv"
# The same for AlphaZero's log
cp "$AZ/log.csv" "$RUN/log_$(basename "$AZ").csv"
# Redraw WarpZero's own graph page, which now has Elo curves too (a failure here must not fail the job)
"$PY" eval/report.py "$TD" || echo "report failed"
# The same for AlphaZero's own graph page
"$PY" eval/report.py "$AZ" || echo "report failed"

# Every head-to-head match is also recorded as a row of head_to_head.csv in this job's folder
H2H="--csv $RUN/head_to_head.csv"
# 2. Final network against final network, no search for either side
"$PY" -u eval/head_to_head.py "$TD/latest.pt" "$AZ/latest.pt" --games 1000 \
    $H2H --label "networks only"
# 3. The same, but AlphaZero searches 32 simulations before every move (how it plays in practice)
"$PY" -u eval/head_to_head.py "$TD/latest.pt" "$AZ/latest.pt" --games 200 --sims-b 32 \
    $H2H --label "vs AlphaZero + search"
# 4. Fair to WarpZero too: both sides get the same 32-simulation search at play time
"$PY" -u eval/head_to_head.py "$TD/latest.pt" "$AZ/latest.pt" --games 200 --sims-a 32 --sims-b 32 \
    $H2H --label "both searching"

# Draw the graphs of this comparison into its folder (a failure here must not fail the job)
"$PY" eval/report.py "$RUN" || echo "report failed"
# Mark the end of the job in the log
echo "COMPARISON DONE"
