#!/usr/bin/env bash
# Keep the copy of this project on Euler in step with this folder.
# The laptop is the source of truth: edit here, sync, run there.
#
#   ./sync_to_euler.sh          send the code to Euler
#   ./sync_to_euler.sh pull     bring job results back (logs and tables, not checkpoints)
#   ./sync_to_euler.sh pull-all the same, plus every checkpoint (*.pt, gigabytes)

set -e
cd "$(dirname "$0")"
HOST=euler
DEST=759_project

if [ "$1" = "pull" ] || [ "$1" = "pull-all" ]; then
    mkdir -p runs
    # Checkpoints are skipped unless asked for: Euler's login node drops long transfers.
    SKIP=$([ "$1" = "pull" ] && echo "--exclude=*.pt" || true)
    rsync -az --partial $SKIP "$HOST:$DEST/runs/" runs/
    echo "Pulled results from $HOST:$DEST/runs/ $([ -n "$SKIP" ] && echo "(checkpoints left on Euler)")"
    python3 eval/report.py --index runs
    exit 0
fi

ssh "$HOST" "mkdir -p $DEST/runs"
# --delete mirrors deletions, but an excluded path is never sent and never deleted,
# which is what keeps the job outputs on Euler safe.
rsync -az --delete \
    --exclude '.git/' \
    --exclude '.DS_Store' \
    --exclude '.claude/' \
    --exclude 'proposal-template*.docx' \
    --exclude '*.pptx' \
    --exclude '*.zip' \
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
echo "Synced to $HOST:$DEST/"
