#!/usr/bin/env bash
# Encoder from random weights, pilot: seed 0, arms on and off. Three robots: the pusher and the
# gripper with the shared top-down camera, and the gripper with a camera of its own (view side).
# Then, for each arm and each gripper: the pairs, the maps, and the swap test in both directions
# with the pusher. Last, the pairs and the maps of the first weights (the control without training).
# Two lanes, one for each form. A finished step does not run again, so a second start continues.
#
# The gripper trains for 3,000 steps: in a short test it reaches a success of 1.00 after 1,000 steps.
# The pusher trains for the 12,000 steps of the gate. The own task and the swap use the seeds of
# the gate, so the numbers compare with runs/report.md.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="uv run --locked python"
RUNS=explore/runs_scratch
LOG=$RUNS/logs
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

run() {  # run <form> <view> <arm> <steps>: train, then the own task. The run directory is <prefix><form>_scratch_<arm>_s0.
  local f=$1 v=$2 a=$3 steps=$4 name
  name="${f}_scratch_${a}_s0"; [ "$v" = top ] || name="${v}_$name"
  step "train_$name" $PY explore/train_scratch.py --form "$f" --view "$v" --arm "$a" --seed 0 --steps "$steps" || return 1
  step "own_$name" $PY explore/run_scratch.py own_task --run "$RUNS/$name" --envs 256 || return 1
}

pusher_lane() { run pusher top on 12000 && run pusher top off 12000; }
gripper_lane() { local a; for a in on off; do run gripper top "$a" 3000 && run gripper side "$a" 3000 || return 1; done; }

pusher_lane & p=$!
gripper_lane & g=$!
wait $p; rp=$?
wait $g; rg=$?
if [ $rp -ne 0 ] || [ $rg -ne 0 ]; then
  echo "$(date '+%F %T') a lane failed; read the last log in $LOG" >> "$LOG/status"
  exit 1
fi
for a in on off; do
  A="pusher_scratch_${a}_s0"
  for B in "gripper_scratch_${a}_s0" "side_gripper_scratch_${a}_s0"; do
    step "pairs_$B" $PY explore/run_scratch.py pairs --a "$A" --b "$B" --scenes 6000 --seed 7 --robot-pose free || exit 1
    step "align_$B" $PY explore/run_scratch.py align --pairs "${A}__${B}.pt" || exit 1
    # The swap needs two runs that pass rule G1, as in the gate.
    if [ -f "$LOG/own_$A.rule_failed" ] || [ -f "$LOG/own_$B.rule_failed" ]; then
      echo "$(date '+%F %T') swap of $A and $B left out: a run failed rule G1" >> "$LOG/status"
      continue
    fi
    step "swap_${B}_ab" $PY explore/run_scratch.py swap --donor "$A" --recipient "$B" --align "${A}__${B}.pt" $SEEDS --skip-variant || exit 1
    step "swap_${B}_ba" $PY explore/run_scratch.py swap --donor "$B" --recipient "$A" --align "${A}__${B}.pt" $SEEDS --skip-variant || exit 1
  done
done
A="pusher_scratch_on_s0_first"       # the first weights are the same in both arms
for B in "gripper_scratch_on_s0_first" "side_gripper_scratch_on_s0_first"; do
  step "pairs_$B" $PY explore/run_scratch.py pairs --a "$A" --b "$B" --scenes 6000 --seed 7 --robot-pose free || exit 1
  step "align_$B" $PY explore/run_scratch.py align --pairs "${A}__${B}.pt" || exit 1
done
echo "$(date '+%F %T') all done" >> "$LOG/status"
