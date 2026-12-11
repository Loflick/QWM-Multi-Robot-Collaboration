#!/usr/bin/env bash
# E0b: train and evaluate one QWM team for each job, one GPU process at a time.
#
# Usage: bash jev/e0/e0b_queue.sh JOB [JOB ...]
#   JOB is <variant>:<condition>, for example movers_fast:base or 2d:lag4.
#   Variants (jev/DESIGN.md section 8): 2d, 2d_momentum, movers_slow, movers_fast.
#   Conditions: base (trained at lag 1), lag2, lag4, lag8 (trained at that lag), and the oracle path
#   of jev/e0/ORACLE.md: p1 (the object record in the observation) and p12 (also in the message).
#
#   QWM_PYTHON  Python of the QWM environment. Default: <repository>/.venv/bin/python
#   E0B_OUT     folder of the runs. Default: <repository>/runs/e0b. Git ignores runs/.
#   STEPS       batched env steps of the training. Default: 12000
#   SEED        training seed. Default: 0
#   EVAL_ENVS, EVAL_BATCHES  size of one evaluation. Default: 256 and 8 (2048 episodes)
#   SMOKE=1     a short run into <E0B_OUT>/smoke, to test the path
#
# Output: <E0B_OUT>/<variant>/<condition>_s<seed>/ with run.env, data/, checkpoints/, results/.
# The evaluation uses search depth 2 and seed 1000, with the forward correction ("roll") and without
# it ("hold"). A lag condition is evaluated at its own lag, each other condition at lag 1, 2, 4, 8.
#
# A step whose result file exists is skipped, so a second start continues. A run folder holds the
# settings in run.env. A start with other settings for the same folder stops.
# WARNING: start this script from a checkout that nothing edits. Each step starts a new Python.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P="${QWM_PYTHON:-$ROOT/.venv/bin/python}"
STEPS="${STEPS:-12000}"
SEED="${SEED:-0}"
EVAL_ENVS="${EVAL_ENVS:-256}"
EVAL_BATCHES="${EVAL_BATCHES:-8}"
OUT="${E0B_OUT:-$ROOT/runs/e0b}"
MIN_FREE_GB=12
# With --smoke the pipeline scripts use other file names. These three values follow them.
SMOKE_FLAGS=(); DATA=data/offline.pt; NAME=belief
if [ "${SMOKE:-0}" = 1 ]; then
  OUT="$OUT/smoke"; EVAL_ENVS=16; EVAL_BATCHES=1
  SMOKE_FLAGS=(--smoke); DATA=data/offline_smoke.pt; NAME=belief_smoke
fi
if [ ! -x "$P" ]; then
  echo "No Python at $P. Set QWM_PYTHON to the Python of the QWM environment, then start again." >&2
  exit 1
fi
if [ "$#" -eq 0 ]; then
  echo "No job. Usage: bash jev/e0/e0b_queue.sh <variant>:<condition> ..." >&2
  exit 1
fi

# Set SIM, OPTS, LAG, EVAL_LAGS, and TRAIN_EXTRA for one job, or stop with a message.
parse_job() {
  local variant="${1%%:*}" condition="${1#*:}"
  TRAIN_EXTRA=()
  case "$variant" in
    2d|2d_momentum) SIM="$variant"; OPTS="" ;;
    movers_slow) SIM=2d; OPTS="num_movers=4,mover_speed=0.3:0.6" ;;
    movers_fast) SIM=2d; OPTS="num_movers=4,mover_speed=0.9:1.5" ;;
    *) echo "Unknown variant '$variant' in job '$1'. Use 2d, 2d_momentum, movers_slow, or movers_fast." >&2; exit 1 ;;
  esac
  case "$condition" in
    base) LAG=1; EVAL_LAGS="1 2 4 8" ;;
    lag2|lag4|lag8) LAG="${condition#lag}"; EVAL_LAGS="$LAG" ;;
    p1|p12)
      LAG=1; EVAL_LAGS="1 2 4 8"; OPTS="${OPTS:+$OPTS,}object_record=true"
      # An "if", not "&&": a false test as the last command would end the script under "set -e".
      if [ "$condition" = p12 ]; then TRAIN_EXTRA=(--message-record); fi ;;
    *) echo "Unknown condition '$condition' in job '$1'. Use base, lag2, lag4, lag8, p1, or p12." >&2; exit 1 ;;
  esac
}
for job in "$@"; do parse_job "$job"; done   # a wrong job stops the queue before any work

mkdir -p "$OUT"
exec 9>"$OUT/gpu.lock"
if ! flock -n 9; then
  echo "A queue runs already (lock $OUT/gpu.lock). Wait for it, then start again." >&2
  exit 1
fi
export PYTHONPATH="$ROOT"
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
note() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }
# This machine does not come back from an out-of-memory state without a person. Stop before it.
need_memory() {
  local free_gb
  free_gb="$(free -g | awk '/^Mem:/ {print $7}')"
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    note "stopped: $free_gb GB of memory available, the limit is $MIN_FREE_GB GB. Free memory, then start again."
    exit 1
  fi
}

for job in "$@"; do
  parse_job "$job"
  run="$OUT/${job%%:*}/${job#*:}_s${SEED}"
  mkdir -p "$run/results/logs" "$run/results/e0b"
  cd "$run"
  settings="QWM_SIM=$SIM QWM_ENV_OPTS=$OPTS LAG=$LAG SEED=$SEED STEPS=$STEPS"
  [ "${#TRAIN_EXTRA[@]}" -eq 0 ] || settings="$settings TRAIN=${TRAIN_EXTRA[*]}"
  if [ -e run.env ] && [ "$(head -n 1 run.env)" != "$settings" ]; then
    note "$job: stopped: $run/run.env holds other settings. Use another E0B_OUT or remove the folder."
    exit 1
  fi
  [ -e run.env ] || printf '%s\ncommit %s\n' "$settings" "$COMMIT" > run.env
  export QWM_SIM="$SIM" QWM_ENV_OPTS="$OPTS"

  if [ ! -e "$DATA" ] || [ ! -e results/offline.json ]; then
    need_memory
    note "$job: collect the offline data"
    "$P" "$ROOT/scripts/collect_offline.py" --envs 256 --steps 800 --seed "$SEED" "${SMOKE_FLAGS[@]}" > results/logs/collect.log 2>&1 \
      || { note "$job: failed: collect_offline.py, see $run/results/logs/collect.log"; exit 1; }
  fi
  # train.py writes belief.pt during the training, so the end of the step is its result file.
  if [ ! -e "results/train_${NAME}_final.json" ]; then
    need_memory
    note "$job: train at lag $LAG, $STEPS steps, seed $SEED, commit ${COMMIT:0:7}"
    "$P" "$ROOT/scripts/train.py" --obs belief --steps "$STEPS" --seed "$SEED" --lag "$LAG" --out belief "${TRAIN_EXTRA[@]}" "${SMOKE_FLAGS[@]}" \
      > results/logs/train_belief.log 2>&1 \
      || { note "$job: failed: train.py, see $run/results/logs/train_belief.log"; exit 1; }
  fi
  for lag in $EVAL_LAGS; do
    for move in roll hold; do
      result="results/e0b/depth2_lag${lag}_${move}.json"
      [ -e "$result" ] && continue
      need_memory
      flag=(); [ "$move" = hold ] && flag=(--no-roll)
      "$P" "$ROOT/scripts/evaluate.py" --ckpt "checkpoints/${NAME}_best.pt" --depth 2 --lag "$lag" "${flag[@]}" \
        --envs "$EVAL_ENVS" --batches "$EVAL_BATCHES" --seed 1000 --out "$result" > "results/logs/eval_lag${lag}_${move}.log" 2>&1 \
        || { note "$job: failed: evaluate.py at lag $lag ($move), see $run/results/logs/eval_lag${lag}_${move}.log"; exit 1; }
    done
  done
  note "$job: done"
done
note "all done"
