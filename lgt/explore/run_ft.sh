#!/usr/bin/env bash
# Unfrozen backbone pilot: four seed 0 runs (both forms, arms on and off), then for each arm the
# pairs, the maps, and the swap test in both directions. Two lanes, one for each form.
# A finished step does not run again, so a second start continues.
#
# The gripper trains for 3,000 steps: its frozen runs reach a success of 0.95 after 500 steps, and
# one step with the larger backbone takes about 4 s. The pusher trains for the 12,000 steps of the gate.
# The own task and the swap use the seeds of the gate, so the numbers compare with runs/report.md.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="uv run --locked python"
LOG=explore/runs_ft/logs
mkdir -p "$LOG"
SEEDS="--select-seeds 2000 2001 2002 2003 2004 2005 --report-seeds 3000 3001 3002 3003 3004 3005 --envs 256"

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

lane() {  # lane <form> <steps>
  local f=$1 steps=$2 a
  for a in on off; do
    step "train_${f}_$a" $PY explore/train_finetune.py --form "$f" --arm "$a" --seed 0 --steps "$steps" --checkpointing || return 1
    step "own_${f}_$a" $PY explore/run_finetuned.py own_task --form "$f" --arm "$a" --seed 0 --envs 256 || return 1
  done
}

lane pusher 12000 & p=$!
lane gripper 3000 & g=$!
wait $p; rp=$?
wait $g; rg=$?
if [ $rp -ne 0 ] || [ $rg -ne 0 ]; then
  echo "$(date '+%F %T') a lane failed; read the last log in $LOG" >> "$LOG/status"
  exit 1
fi
for a in on off; do
  A="pusher_dinov2_${a}_s0"; B="gripper_siglip_${a}_s0"
  step "pairs_$a" $PY explore/run_finetuned.py pairs --a "$A" --b "$B" --scenes 6000 --seed 7 --robot-pose free || exit 1
  step "align_$a" $PY explore/run_finetuned.py align --pairs "${A}__${B}.pt" || exit 1
  # The swap needs two runs that pass rule G1, as in the gate.
  if [ -f "$LOG/own_pusher_$a.rule_failed" ] || [ -f "$LOG/own_gripper_$a.rule_failed" ]; then
    echo "$(date '+%F %T') swap of arm $a left out: a run failed rule G1" >> "$LOG/status"
    continue
  fi
  step "swap_${a}_ab" $PY explore/run_finetuned.py swap --donor "$A" --recipient "$B" --align "${A}__${B}.pt" $SEEDS --skip-variant || exit 1
  step "swap_${a}_ba" $PY explore/run_finetuned.py swap --donor "$B" --recipient "$A" --align "${A}__${B}.pt" $SEEDS --skip-variant || exit 1
done
echo "$(date '+%F %T') all done" >> "$LOG/status"
