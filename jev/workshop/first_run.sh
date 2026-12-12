#!/usr/bin/env bash
# First run of the workshop world (jev/WORKSHOP.md section 9). For each body: collect the prior data
# with the scripted controller, train with one seed, and evaluate the best checkpoint with the search
# at depth 2 and with no search.
#
# Usage: QWM_PYTHON=<python of the QWM environment> bash jev/workshop/first_run.sh [body ...]
#        With no body, the five bodies run one after the other.
# Environment: WS_OUT (default <repository>/runs/workshop), SEED (0), STEPS (12000), NOISE (0.2),
#              EVAL_ENVS (256), EVAL_BATCHES (8), SMOKE (1 runs each step in its smoke mode).
# Output: <WS_OUT>/<body>_s<seed>/ with run.env, data/, checkpoints/, results/. The file
#         <WS_OUT>/status holds one line for each step.
# One run at a time: the lock <WS_OUT>/gpu.lock. A step does not start with less than 12 GB of free
# memory. A step whose result file exists does not run again, so a second start continues a run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P="${QWM_PYTHON:?Set QWM_PYTHON to the Python of the QWM environment.}"
OUT="${WS_OUT:-$ROOT/runs/workshop}"
SEED="${SEED:-0}"
STEPS="${STEPS:-12000}"
NOISE="${NOISE:-0.2}"
EVAL_ENVS="${EVAL_ENVS:-256}"
EVAL_BATCHES="${EVAL_BATCHES:-8}"
SMOKE_FLAGS=()
NAME=belief
# The smoke mode also uses a small evaluation, so that the whole run takes about one minute.
if [ "${SMOKE:-0}" = 1 ]; then SMOKE_FLAGS=(--smoke); NAME=belief_smoke; EVAL_ENVS=16; EVAL_BATCHES=1; fi

BODIES=("$@")
[ "${#BODIES[@]}" -gt 0 ] || BODIES=(omni diff car dozer reach)
for body in "${BODIES[@]}"; do
  case "$body" in
    omni|diff|car|dozer|reach) ;;
    *) echo "Unknown body '$body'. Use omni, diff, car, dozer, or reach." >&2; exit 2 ;;
  esac
done
if [ -n "${QWM_ENV_OPTS:-}" ]; then
  echo "QWM_ENV_OPTS is set. It has no effect on the workshop world. Unset it and start again." >&2
  exit 2
fi

mkdir -p "$OUT"
exec 9> "$OUT/gpu.lock"
if ! flock -n 9; then
  echo "Another run holds $OUT/gpu.lock. Wait until it ends, then start again." >&2
  exit 1
fi
export PYTHONPATH="$ROOT" QWM_SIM=workshop
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"

note() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }

need_memory() {
  local free_gb
  free_gb="$(free -g | awk '/^Mem:/ {print $7}')"
  if [ "$free_gb" -lt 12 ]; then
    note "stopped: ${free_gb} GB of memory are free and 12 are needed. Free memory, then start again."
    exit 1
  fi
}

for body in "${BODIES[@]}"; do
  run="$OUT/${body}_s${SEED}"
  mkdir -p "$run/results/logs"
  cd "$run"
  settings="QWM_SIM=workshop QWM_BODY=$body QWM_WS_OPTS=${QWM_WS_OPTS:-} SEED=$SEED STEPS=$STEPS NOISE=$NOISE SMOKE=${SMOKE:-0}"
  if [ -e run.env ] && [ "$(head -n 1 run.env)" != "$settings" ]; then
    note "$body: stopped: $run/run.env holds other settings. Use another WS_OUT or remove the folder."
    exit 1
  fi
  [ -e run.env ] || printf '%s\ncommit %s\n' "$settings" "$COMMIT" > run.env
  export QWM_BODY="$body"

  if [ ! -e results/offline.json ]; then
    need_memory
    note "$body: collect the prior data"
    "$P" "$ROOT/scripts/collect_offline.py" --envs 256 --steps 800 --noise "$NOISE" --seed "$SEED" "${SMOKE_FLAGS[@]}" \
      > results/logs/collect.log 2>&1 \
      || { note "$body: failed: collect_offline.py, see $run/results/logs/collect.log"; exit 1; }
  fi
  # train.py writes its checkpoint during the training, so the end of the step is its result file.
  if [ ! -e "results/train_${NAME}_final.json" ]; then
    need_memory
    note "$body: train, $STEPS steps, seed $SEED, commit ${COMMIT:0:7}"
    "$P" "$ROOT/scripts/train.py" --obs belief --steps "$STEPS" --seed "$SEED" --out belief "${SMOKE_FLAGS[@]}" \
      > results/logs/train.log 2>&1 \
      || { note "$body: failed: train.py, see $run/results/logs/train.log"; exit 1; }
  fi
  for depth in 2 -1; do
    result="results/eval_depth${depth}.json"
    [ -e "$result" ] && continue
    need_memory
    note "$body: evaluate the best checkpoint, search depth $depth (-1 is no search)"
    "$P" "$ROOT/scripts/evaluate.py" --ckpt "checkpoints/${NAME}_best.pt" --depth "$depth" \
      --envs "$EVAL_ENVS" --batches "$EVAL_BATCHES" --seed 1000 --out "$result" > "results/logs/eval_depth${depth}.log" 2>&1 \
      || { note "$body: failed: evaluate.py at depth $depth, see $run/results/logs/eval_depth${depth}.log"; exit 1; }
  done
  note "$body: done"
done
note "all done"
