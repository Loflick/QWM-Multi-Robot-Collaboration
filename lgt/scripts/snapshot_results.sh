#!/usr/bin/env bash
# Copy the small result files of runs/ to results/gate/, because git ignores runs/.
# runs/ stays the source. The copy holds no checkpoint, no data file, and no log.
#
#     scripts/snapshot_results.sh && git add results/gate
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d runs ] || { echo "runs/ does not exist below $(pwd); nothing was copied. Run the gate first." >&2; exit 1; }
mkdir -p results/gate
rsync -a --delete --prune-empty-dirs \
    --exclude '/smoke/' \
    --include '/gate/' --include '/gate/done/***' --include '/gate/rule_failed/***' \
    --include '/gate/status' --include '/gate/STOPPED' --include '/gate/DONE' --exclude '/gate/*' \
    --include '*/' --include '*.json' --include '*.md' --exclude '*' \
    runs/ results/gate/
echo "results/gate holds $(find results/gate -type f | wc -l) files, $(du -sh results/gate | cut -f1)"
