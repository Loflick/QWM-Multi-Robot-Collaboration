#!/usr/bin/env bash
# First run of the workshop world (jev/WORKSHOP.md section 9). For each body: collect the prior data
# with the scripted controller, train with one seed, and evaluate the best checkpoint with the search
# at depth 2 and with no search.
#
# Usage: QWM_PYTHON=<python of the QWM environment> bash jev/workshop/first_run.sh [body ...]
#        With no body, the five bodies run one after the other.
# Environment: WS_OUT (default <repository>/runs/workshop), SEED (0), STEPS (12000), NOISE (0.2),
#              EVAL_ENVS (256), EVAL_BATCHES (8), SELECT_SEED (2000), EVAL_SEED (3000),
#              STOP_WINDOW (0), STOP_GAIN (0.01), STOP_MIN (0), EVAL_POLICY (mean), SMOKE (1 runs each
#              step in its smoke mode).
# SELECT_SEED is the first seed of the scenes that pick the best checkpoint during the training.
# EVAL_SEED is the first seed of the scenes of the two evaluations after the training. Its default
# is the set of the rule selection. The sets of scenes and their uses are in jev/LABELS.md section
# 10.4; keep them apart. The scenes of the report start at seed 1000: use them for a report only.
# STOP_WINDOW is the window of the stop rule of train.py in steps. With 0 the training has STEPS
# steps. With a window, STEPS is the longest training, and the training stops before it when the
# mean evaluation success of the last window is less than STOP_GAIN above that of the window before.
# The training does not stop while that mean is STOP_MIN or less: with 0, a training with no success
# yet runs on to STEPS.
# EVAL_POLICY is the action of the evaluation during the training: mean or sample. That evaluation
# picks the best checkpoint and feeds the stop rule.
# Output: <WS_OUT>/<body>_s<seed>/ with run.env, data/, checkpoints/, results/. The file
#         <WS_OUT>/status holds one line for each step.
# A start stops before the first step when the tracked files have changes that are not committed
# (SMOKE=1 continues and writes "dirty" after the commit in run.env), or when the run.env of a body
# holds other settings or another commit. A folder of a run before SELECT_SEED, EVAL_ENVS, and
# EVAL_BATCHES were in run.env holds other settings, so it is refused.
# One run at a time on this machine: the lock ${XDG_RUNTIME_DIR:-/tmp}/qwm_workshop_run.lock. A step
# does not start with less than 12 GB of free memory. A step whose result file exists does not run
# again, so a second start continues a run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P="${QWM_PYTHON:?Set QWM_PYTHON to the Python of the QWM environment.}"
# The steps run inside the body folder, so a relative WS_OUT becomes absolute here.
OUT="$(realpath -m "${WS_OUT:-$ROOT/runs/workshop}")"
SEED="${SEED:-0}"
STEPS="${STEPS:-12000}"
NOISE="${NOISE:-0.2}"
EVAL_ENVS="${EVAL_ENVS:-256}"
EVAL_BATCHES="${EVAL_BATCHES:-8}"
SELECT_SEED="${SELECT_SEED:-2000}"
EVAL_SEED="${EVAL_SEED:-3000}"
STOP_WINDOW="${STOP_WINDOW:-0}"
STOP_GAIN="${STOP_GAIN:-0.01}"
STOP_MIN="${STOP_MIN:-0}"
EVAL_POLICY="${EVAL_POLICY:-mean}"
LOCK="${XDG_RUNTIME_DIR:-/tmp}/qwm_workshop_run.lock"
SMOKE_FLAGS=()
NAME=belief
OFFLINE=offline
# The smoke mode also uses a small evaluation, so that the whole run takes about one minute. Its steps
# write files with the suffix _smoke.
if [ "${SMOKE:-0}" = 1 ]; then
  SMOKE_FLAGS=(--smoke); NAME=belief_smoke; OFFLINE=offline_smoke; EVAL_ENVS=16; EVAL_BATCHES=1
fi

BODIES=("$@")
[ "${#BODIES[@]}" -gt 0 ] || BODIES=(omni diff car reach fork)
for body in "${BODIES[@]}"; do
  case "$body" in
    omni|diff|car|reach|fork) ;;
    *) echo "Unknown body '$body'. Use omni, diff, car, reach, or fork." >&2; exit 2 ;;
  esac
done
if [ -n "${QWM_ENV_OPTS:-}" ]; then
  echo "QWM_ENV_OPTS is set. It has no effect on the workshop world. Unset it and start again." >&2
  exit 2
fi

COMMIT="$(git -C "$ROOT" rev-parse HEAD)" \
  || { echo "Cannot read the commit of $ROOT. Nothing ran. Start the script from a git checkout." >&2; exit 2; }
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]; then
  if [ "${SMOKE:-0}" != 1 ]; then
    echo "The tracked files of $ROOT have changes that are not committed. Nothing ran." \
      "Commit the changes, then start again. A smoke run (SMOKE=1) accepts the changes." >&2
    exit 2
  fi
  COMMIT="$COMMIT dirty"
fi

mkdir -p "$OUT"
exec 9> "$LOCK"
if ! flock -n 9; then
  echo "Another run of first_run.sh holds $LOCK. Nothing ran. Wait until that run ends, then start again." >&2
  exit 1
fi
export PYTHONPATH="$ROOT" QWM_SIM=workshop

note() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }

settings_of() {
  echo "QWM_SIM=workshop QWM_BODY=$1 QWM_WS_OPTS=${QWM_WS_OPTS:-} SEED=$SEED STEPS=$STEPS NOISE=$NOISE" \
    "EVAL_ENVS=$EVAL_ENVS EVAL_BATCHES=$EVAL_BATCHES SELECT_SEED=$SELECT_SEED EVAL_SEED=$EVAL_SEED" \
    "STOP_WINDOW=$STOP_WINDOW STOP_GAIN=$STOP_GAIN STOP_MIN=$STOP_MIN EVAL_POLICY=$EVAL_POLICY SMOKE=${SMOKE:-0}"
}

# Check each body before the first step, so a mismatch does not stop the run after some bodies.
for body in "${BODIES[@]}"; do
  env_file="$OUT/${body}_s${SEED}/run.env"
  [ -e "$env_file" ] || continue
  if [ "$(sed -n 1p "$env_file")" != "$(settings_of "$body")" ]; then
    note "$body: stopped before the first step: $env_file holds other settings. Use another WS_OUT or remove the folder."
    exit 1
  fi
  if [ "$(sed -n 2p "$env_file")" != "commit $COMMIT" ]; then
    note "$body: stopped before the first step: $env_file holds '$(sed -n 2p "$env_file")', and the checkout is at" \
      "'commit $COMMIT'. Check out that commit, or use another WS_OUT."
    exit 1
  fi
done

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
  # Line 3 names the software and the device. It is a record only: a restart does not compare it.
  [ -e run.env ] || printf '%s\ncommit %s\n%s\n' "$(settings_of "$body")" "$COMMIT" \
    "$("$P" -c 'import sys, torch; print("python", sys.version.split()[0], "torch", torch.__version__, "device", torch.cuda.get_device_name(0).replace("=", "-") if torch.cuda.is_available() else "cpu")' 2>/dev/null || echo "software not read")" > run.env
  export QWM_BODY="$body"

  if [ ! -e "results/${OFFLINE}.json" ]; then
    need_memory
    note "$body: collect the prior data"
    "$P" "$ROOT/scripts/collect_offline.py" --envs 256 --steps 800 --noise "$NOISE" --seed "$SEED" "${SMOKE_FLAGS[@]}" \
      > results/logs/collect.log 2>&1 \
      || { note "$body: failed: collect_offline.py, see $run/results/logs/collect.log"; exit 1; }
  fi
  # train.py writes its checkpoint during the training, so the end of the step is its result file.
  if [ ! -e "results/train_${NAME}_final.json" ]; then
    need_memory
    note "$body: train, up to $STEPS steps, stop window $STOP_WINDOW, seed $SEED, commit ${COMMIT:0:7}"
    "$P" "$ROOT/scripts/train.py" --obs belief --steps "$STEPS" --seed "$SEED" --eval-seed "$SELECT_SEED" \
      --stop-window "$STOP_WINDOW" --stop-gain "$STOP_GAIN" --stop-min "$STOP_MIN" --eval-policy "$EVAL_POLICY" \
      --out belief "${SMOKE_FLAGS[@]}" > results/logs/train.log 2>&1 \
      || { note "$body: failed: train.py, see $run/results/logs/train.log"; exit 1; }
  fi
  for depth in 2 -1; do
    result="results/eval_depth${depth}.json"
    [ -e "$result" ] && continue
    need_memory
    note "$body: evaluate the best checkpoint, search depth $depth (-1 is no search)"
    "$P" "$ROOT/scripts/evaluate.py" --ckpt "checkpoints/${NAME}_best.pt" --depth "$depth" \
      --envs "$EVAL_ENVS" --batches "$EVAL_BATCHES" --seed "$EVAL_SEED" --out "$result" > "results/logs/eval_depth${depth}.log" 2>&1 \
      || { note "$body: failed: evaluate.py at depth $depth, see $run/results/logs/eval_depth${depth}.log"; exit 1; }
  done
  note "$body: done"
done
note "all done"
