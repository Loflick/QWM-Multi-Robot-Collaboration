#!/usr/bin/env bash
# The trainings of jev/design/FASTER_TRAINING.md sections 7, 10, and 11: one body, some seeds, the arms one after the other.
#
# Usage: QWM_PYTHON=<python of the QWM environment> QWM_WS_OPTS=<task options> OUT=<run folder> \
#          practice_runs.sh <body> <arm>:<seed> [<arm>:<seed> ...]
# An arm is none (plain), retry, label, always, learn, learnall, or end. Each training writes <OUT>/<body>_<arm>_s<seed>/results/train_belief.jsonl.
# The arms of one seed read the same prior data in <OUT>/data_<body>_s<seed>. A training that ended does not
# run again. One that stopped in the middle starts again from step 0. The commit must be clean.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P="${QWM_PYTHON:?Set QWM_PYTHON to the Python of the QWM environment.}"
: "${QWM_WS_OPTS:?Set QWM_WS_OPTS to the task options of the plain baseline.}"
OUT="$(realpath -m "${OUT:?Set OUT to the run folder.}")"
STEPS="${STEPS:-20000}"
BODY="${1:?Give the body, then the trainings as <arm>:<seed>.}"; shift
[ "$#" -gt 0 ] || { echo "No training is named. Give <arm>:<seed>. Nothing ran." >&2; exit 2; }
for item in "$@"; do
  [[ "$item" =~ ^(none|retry|label|always|learn|learnall|end):[0-9]+$ ]] || { echo "'$item' is not <none|retry|label|always|learn|learnall|end>:<seed>. Nothing ran." >&2; exit 2; }
done
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] \
  || { echo "Tracked files of $ROOT have changes. Nothing ran. Commit them first." >&2; exit 2; }
export QWM_WS_OPTS QWM_BODY="$BODY" QWM_SIM=workshop PYTHONPATH="$ROOT"
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
mkdir -p "$OUT"
exec 9> "${XDG_RUNTIME_DIR:-/tmp}/qwm_workshop_run.lock"
flock -n 9 || { echo "Another workshop run holds the lock. Nothing ran." >&2; exit 1; }
note() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }
need_memory() {
  local free_gb; free_gb="$(free -g | awk '/^Mem:/ {print $7}')"
  [ "$free_gb" -ge 12 ] || { note "stopped: $free_gb GB of memory are free and 12 are needed"; exit 1; }
}
for item in "$@"; do
  arm="${item%%:*}"; seed="${item##*:}"
  prior="$OUT/data_${BODY}_s$seed"; run="$OUT/${BODY}_${arm}_s$seed"
  mkdir -p "$prior" "$run/results" "$run/data"
  if [ ! -e "$prior/results/offline.json" ]; then
    need_memory; note "$BODY seed $seed: collect the prior data"
    (cd "$prior" && "$P" "$ROOT/scripts/collect_offline.py" --envs 256 --steps 800 --noise 0.2 --seed "$seed" > collect.log 2>&1) \
      || { note "failed: collect_offline.py, see $prior/collect.log"; exit 1; }
  fi
  [ -e "$run/results/train_belief_final.json" ] && { note "$BODY $arm seed $seed: ended before"; continue; }
  need_memory; note "$BODY $arm seed $seed: train $STEPS steps, commit ${COMMIT:0:7}"
  printf 'QWM_SIM=workshop QWM_BODY=%s QWM_WS_OPTS=%s SEED=%s STEPS=%s PRACTICE=%s\ncommit %s\n' \
    "$BODY" "$QWM_WS_OPTS" "$seed" "$STEPS" "$arm" "$COMMIT" > "$run/run.env"
  (cd "$run" && "$P" "$ROOT/scripts/train.py" --obs belief --steps "$STEPS" --seed "$seed" --eval-seed 2000 --eval-policy sample \
    --offline "$prior/data/offline.pt" --practice "$arm" --out belief > train.log 2>&1) \
    || { note "failed: train.py, see $run/train.log"; exit 1; }
done
note "all done"
