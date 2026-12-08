#!/usr/bin/env bash
# Scramble test: four seed 0 runs on scrambled features, then the pairs and the maps of each arm.
# Two lanes, one for each form. A finished step does not run again, so a second start continues.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
R="uv run --locked python explore/run_scrambled.py"
LOG=explore/runs/logs
mkdir -p "$LOG"

step() {  # step <name> <command...>. Exit code 2 is a rule failure: it is recorded and the test goes on.
  local name=$1; shift
  [ -f "$LOG/$name.done" ] && return 0
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') $name exit $rc" >> "$LOG/status"
  [ $rc -eq 0 ] || [ $rc -eq 2 ] || return $rc
  [ $rc -eq 2 ] && touch "$LOG/$name.rule_failed"
  touch "$LOG/$name.done"
}

lane() {
  local f=$1 a
  step "collect_$f" $R collect --form "$f" --seed 0 --envs 256 --steps 800 --noise 0.2 || return 1
  for a in on off; do
    step "train_${f}_$a" $R train --form "$f" --arm "$a" --seed 0 --envs 256 --steps 12000 || return 1
    # Env seeds 6000 to 6002: the report seeds 3000 to 3005 stay with the registered runs.
    step "own_${f}_$a" $R own_task --form "$f" --arm "$a" --seed 0 --envs 256 --seeds 6000 6001 6002 || return 1
  done
}

lane pusher & p=$!
lane gripper & g=$!
wait $p; rp=$?
wait $g; rg=$?
if [ $rp -ne 0 ] || [ $rg -ne 0 ]; then
  echo "$(date '+%F %T') a lane failed; read the last log in $LOG" >> "$LOG/status"
  exit 1
fi
for a in on off; do
  step "pairs_$a" $R pairs --a "pusher_dinov2_${a}_s0" --b "gripper_siglip_${a}_s0" --scenes 6000 --seed 7 --robot-pose free || exit 1
  step "align_$a" $R align --pairs "pusher_dinov2_${a}_s0__gripper_siglip_${a}_s0.pt" || exit 1
done
echo "$(date '+%F %T') all done" >> "$LOG/status"
