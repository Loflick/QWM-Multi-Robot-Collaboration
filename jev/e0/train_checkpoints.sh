#!/usr/bin/env bash
# Train the QWM belief checkpoints that E0a reads. One simulator after the other, one GPU process
# at a time. The steps and the arguments are those of scripts/run_all.sh.
#
# Usage: bash jev/e0/train_checkpoints.sh [SIM ...]      default: 2d 2d_momentum
#   QWM_PYTHON  Python of the QWM environment. Default: <repository>/.venv/bin/python
#   STEPS       batched env steps of the training. Default: 12000
#   SEED        training seed. Default: 0
# Output: runs/jev_e0/<sim>_s<seed>/checkpoints/belief_best.pt. Git ignores runs/.
# A step whose output exists is skipped, so a second start continues.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P="${QWM_PYTHON:-$ROOT/.venv/bin/python}"
STEPS="${STEPS:-12000}"
SEED="${SEED:-0}"
OUT="$ROOT/runs/jev_e0"
if [ ! -x "$P" ]; then
  echo "No Python at $P. Set QWM_PYTHON to the Python of the QWM environment, then start again." >&2
  exit 1
fi
mkdir -p "$OUT"
exec 9>"$OUT/train.lock"
if ! flock -n 9; then
  echo "This script runs already (lock $OUT/train.lock). Wait for it, then start again." >&2
  exit 1
fi
export PYTHONPATH="$ROOT"
[ "$#" -gt 0 ] || set -- 2d 2d_momentum
note() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }
for sim in "$@"; do
  run="$OUT/${sim}_s${SEED}"
  mkdir -p "$run/results/logs"
  cd "$run"
  export QWM_SIM="$sim"
  # train.py writes belief.pt during the training, so the end of a step is its result file, not the
  # checkpoint. A step that stopped early runs again.
  if [ ! -e data/offline.pt ] || [ ! -e results/offline.json ]; then
    note "$sim: collect the offline data"
    "$P" "$ROOT/scripts/collect_offline.py" --envs 256 --steps 800 --seed "$SEED" > results/logs/collect.log 2>&1 \
      || { note "$sim: failed: collect_offline.py, see $run/results/logs/collect.log"; exit 1; }
  fi
  if [ ! -e results/train_belief_final.json ]; then
    note "$sim: train the belief agent, $STEPS steps, seed $SEED"
    "$P" "$ROOT/scripts/train.py" --obs belief --steps "$STEPS" --seed "$SEED" --out belief > results/logs/train_belief.log 2>&1 \
      || { note "$sim: failed: train.py, see $run/results/logs/train_belief.log"; exit 1; }
  fi
  note "$sim: done"
done
note "all done"
