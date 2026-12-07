#!/usr/bin/env bash
# Run the gate of PLAN.md section 9, one unit after the other, and stop at the first failure.
#
# State lives in runs/gate/:
#   ready_stage   the highest stage that is released to run (a number; written by hand)
#   done/<unit>   one empty file for each unit that finished and passed its rule
#   logs/<unit>.log
#   STOPPED       written when a unit fails; holds the unit, the exit code, and the log path
#   DONE          written when every unit of every stage passed
#   WAITING       written when the next unit is not released; delete it after a release
#   status        one line: what the gate does now
#
# The script is safe to start again. It skips every unit that has a done file. To retry after a
# failure, repair the cause, delete runs/gate/STOPPED, and start the script again.
# Exit code of a unit: 0 = pass, 2 = it ran and its pass rule fails, other = it did not finish.
set -u
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"
GATE=runs/gate
mkdir -p "$GATE/done" "$GATE/logs"
READY=$(cat "$GATE/ready_stage" 2>/dev/null || echo 0)
PY="uv run --locked python"

say() { echo "$(date '+%F %T') $*" | tee "$GATE/status"; }

# unit <stage> <name> <command...>
unit() {
  local stage=$1 name=$2; shift 2
  [ -f "$GATE/done/$name" ] && return 0
  [ -f "$GATE/STOPPED" ] && exit 1      # another lane stopped the gate
  if [ "$stage" -gt "$READY" ]; then
    say "waiting: unit $name belongs to stage $stage, and only stage $READY is released"
    touch "$GATE/WAITING"       # the watcher does not start the gate again until this file is deleted
    exit 0
  fi
  say "running $name"
  "$@" > "$GATE/logs/$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    touch "$GATE/done/$name"
    return 0
  fi
  return $rc
}

stop() {  # stop <name> <rc>
  local why="it did not finish"
  [ "$2" -eq 2 ] && why="it ran and its pass rule fails"
  printf 'unit: %s\nexit code: %s (%s)\nlog: %s\ntime: %s\n' "$1" "$2" "$why" "$GATE/logs/$1.log" "$(date '+%F %T')" > "$GATE/STOPPED"
  say "STOPPED at $1 (exit code $2: $why). Log: $GATE/logs/$1.log"
  exit 1
}

must() { local name=$2; unit "$@" || stop "$name" $?; }

[ -f "$GATE/STOPPED" ] && { echo "runs/gate/STOPPED exists; repair the cause and delete it first."; exit 1; }
[ -f "$GATE/DONE" ] && { echo "the gate is done."; exit 0; }

# ---- Stage 1: step 0 (frozen features) and step 1 (scripted controllers) ------------------------
must 1 env $PY -c "from lgt.lock import check_environment as c; r = c(); print(r); assert r['cuda_available'], 'no GPU'"
must 1 step1 $PY scripts/step1_controls.py --envs 256 --seeds 0 1 2 3 --noise 0.0 0.2
# A backbone that fails its rule is not a stop yet: the fallbacks of PLAN.md step 0 come next.
for pair in "pusher dinov2" "gripper siglip"; do
  set -- $pair
  unit 1 "step0_$1_$2" $PY scripts/step0_probe.py --backbone "$2" --form "$1" --scenes 20000 --grids 4 8
  rc=$?; [ $rc -eq 0 ] || [ $rc -eq 2 ] || stop "step0_$1_$2" $rc
  [ $rc -eq 2 ] && touch "$GATE/done/step0_$1_$2"     # the report exists; the choice below reads it
done
if [ ! -f "$GATE/done/step0_choice" ] && ! $PY scripts/step0_probe.py --choose > "$GATE/logs/step0_choose.log" 2>&1; then
  for short in augreg resnet18; do
    for form in pusher gripper; do
      unit 1 "step0_${form}_${short}" $PY scripts/step0_probe.py --backbone "$short" --form "$form" --scenes 20000 --grids 4 8
      rc=$?; [ $rc -eq 0 ] || [ $rc -eq 2 ] || stop "step0_${form}_${short}" $rc
      [ $rc -eq 2 ] && touch "$GATE/done/step0_${form}_${short}"
    done
    $PY scripts/step0_probe.py --choose > "$GATE/logs/step0_choose.log" 2>&1 && break
  done
fi
must 1 step0_choice $PY scripts/step0_probe.py --choose

# ---- Later stages are added below when their code has passed its CPU smoke mode -----------------
STAGES_FILE=scripts/gate_stages.sh
if [ -f "$STAGES_FILE" ]; then
  # shellcheck source=/dev/null
  . "$STAGES_FILE"
else
  say "waiting: stage 1 is done; the later stages are not written yet"
  touch "$GATE/WAITING"
  exit 0
fi
