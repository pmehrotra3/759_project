#!/usr/bin/env bash
# Keeps the copy of this project on Euler (the GPU cluster) up to date.
# The Mac is the source of truth: code is only edited here, then pushed over.
#
#   ./sync_to_euler.sh          send the code to Euler
#   ./sync_to_euler.sh pull     bring the job results back from Euler (logs and tables, not checkpoints)
#   ./sync_to_euler.sh pull-all the same, plus every network checkpoint (*.pt, gigabytes)

# Stop at the first command that fails
set -e
# Always work from the folder this script lives in, wherever it was called from
cd "$(dirname "$0")"
# The ssh name of the cluster (set up in ~/.ssh/config)
HOST=euler
# Where the project lives on the cluster (inside the home folder)
DEST=759_project

# If the first argument is "pull" or "pull-all", copy results back instead of sending code
if [ "$1" = "pull" ] || [ "$1" = "pull-all" ]; then
    # Make sure the local runs folder exists
    mkdir -p runs
    # Checkpoints are skipped unless asked for: they are gigabytes, and Euler's login
    # node drops long transfers. The logs, Elo tables and job outputs are a few megabytes.
    SKIP=$([ "$1" = "pull" ] && echo "--exclude=*.pt" || true)
    # Copy the result files from Euler into the local runs folder
    # (--partial keeps half-copied files, so a retry can carry on)
    rsync -az --partial $SKIP "$HOST:$DEST/runs/" runs/
    # Say what happened
    echo "Pulled results from $HOST:$DEST/runs/ $([ -n "$SKIP" ] && echo "(checkpoints left on Euler)")"
    # Rebuild runs/index.html, the list of every run that has a graph page
    python3 eval/report.py --index runs
    # Nothing else to do
    exit 0
fi

# Make sure the project folder and its results folder exist on Euler
ssh "$HOST" "mkdir -p $DEST/runs"
# Send the code. --delete removes files on Euler that were deleted here.
# Files matched by an --exclude are never sent AND never deleted on Euler,
# which is what keeps the job outputs over there safe.
rsync -az --delete \
    --exclude '.git/' \
    --exclude '.DS_Store' \
    --exclude '.claude/' \
    --exclude 'proposal-template*.docx' \
    --exclude 'runs/' \
    --exclude '*.out' \
    --exclude '*.o' \
    --exclude '*.so' \
    --exclude '*.pt' \
    --exclude '__pycache__/' \
    --exclude 'interface/run_games' \
    --exclude 'interface/play' \
    --exclude 'interface/test_rules' \
    --exclude 'interface/test_rules_cpu' \
    --exclude 'interface/test_env' \
    --exclude 'interface/test_env_cpu' \
    --exclude 'interface/bench_throughput' \
    --exclude 'alphazero/test_mcts' \
    --exclude '*.dylib' \
    ./ "$HOST:$DEST/"
# Say what happened
echo "Synced to $HOST:$DEST/"
