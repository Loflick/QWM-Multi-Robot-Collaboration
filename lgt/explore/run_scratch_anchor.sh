#!/usr/bin/env bash
# Experiment C of NEXT.md section 4.7: the pilot of explore/run_scratch.sh again, with a Gaussian
# anchor on z_w. The encoders start from random weights, so this job needs no step 0, no PCA file,
# and no offline file of the gate. For each weight and each arm, one after the other, three robots
# train for each seed:
#   the pusher with the shared top-down camera          (12,000 steps)
#   the gripper with the shared top-down camera         ( 3,000 steps)  -> "no own camera"
#   the gripper with a camera of its own (view side)    ( 3,000 steps)  -> "own camera"
# Two lanes, one for each form. Then, for that arm, each seed, and each gripper: the pairs with
# the pusher, the maps, and the swap test in both directions. So the first arm of ARMS gives its
# result before the next arm trains. Last, the pairs and the maps of the first weights (the
# control without training). A finished step does not run again, so a second start continues.
# The job stops at the first failure that is not a rule failure.
#
# Environment: SEEDS (default "0"), WEIGHTS (default "0.005"), ARMS (default "on off").
# Weight 0 is the pilot without the anchor.
# Files: explore/runs_scratch_anchor/w<W>/; status and marks in explore/runs_scratch_anchor/w<W>/logs/.
# The last line of each status file is "all done", with the list of rule failures, or a failure line.
# Only one copy of this job runs at a time: two copies would train the same run twice on one GPU.
# Start: (SEEDS=... setsid nohup bash explore/run_scratch_anchor.sh >> explore/runs_scratch_anchor/job.out 2>&1 &)
# Stop:  kill -- -$(cat explore/runs_scratch_anchor/job.pid)
set -u
cd "$(dirname "$0")/.." || exit 1
DIR=explore/runs_scratch_anchor
mkdir -p "$DIR"
exec 8> "$DIR/run_scratch_anchor.lock"
flock -n 8 || { echo "another run_scratch_anchor.sh holds $DIR/run_scratch_anchor.lock; this start ends." >&2; exit 1; }
# With setsid this shell leads its process group. Then `kill -- -$(cat "$DIR"/job.pid)` stops the job with all its trainings.
if [ "$(ps -o pgid= -p $$ | tr -d ' ')" = "$$" ]; then
  echo $$ > "$DIR"/job.pid
else
  : > "$DIR"/job.pid
  echo "this job was started without setsid, so job.pid is empty. To stop it, stop its processes by name." >&2
fi
export PYTHONPATH=src
PY="uv run --locked python"
SEEDS=${SEEDS:-0}
WEIGHTS=${WEIGHTS:-0.005}
ARMS=${ARMS:-on off}
SWAP="--select-seeds 2000 2001 2002 2003 2004 2005 --report-seeds 3000 3001 3002 3003 3004 3005 --envs 256 --skip-variant"

step() {  # step <kind> <name> <command...>. Kind "rule": the step can end with a rule failure; it is recorded and the job goes on.
  local kind=$1 name=$2; shift 2
  [ -f "$LOG/$name.done" ] && return 0
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') $name exit $rc" >> "$LOG/status"
  # Exit code 2 alone is not proof: uv and argparse use it for their own errors. The scripts print pass=False.
  if [ $rc -eq 2 ] && [ "$kind" = rule ] && grep -q "pass=False" "$LOG/$name.log"; then
    touch "$LOG/$name.rule_failed"
  elif [ $rc -ne 0 ]; then
    return $rc
  fi
  touch "$LOG/$name.done"
}

fail() { echo "$(date '+%F %T') failed: $*; read the last log in $LOG" >> "$LOG/status"; exit 1; }

run() {  # run <form> <view> <arm> <seed> <steps>: train, then the own task. The run directory is <view prefix><form>_scratch_<arm>_s<seed>.
  local f=$1 v=$2 a=$3 s=$4 steps=$5 name
  name="${f}_scratch_${a}_s${s}"; [ "$v" = top ] || name="${v}_$name"
  step rule "train_$name" $PY explore/run_scratch_anchor.py train --anchor-weight "$W" --form "$f" --view "$v" --arm "$a" --seed "$s" --steps "$steps" || return 1
  step rule "own_$name" $PY explore/run_scratch_anchor.py own_task --anchor-weight "$W" --run "$RUNS/$name" --envs 256 || return 1
}

# One lane for each form: the two views of the gripper read one offline scene file, so they run one after the other.
pusher_lane() { local a=$1 s; for s in $SEEDS; do run pusher top "$a" "$s" 12000 || return 1; done; }
gripper_lane() {
  local a=$1 s
  for s in $SEEDS; do
    run gripper top "$a" "$s" 3000 || return 1
    run gripper side "$a" "$s" 3000 || return 1
  done
}

early() {  # early <lane>: a lane that fails writes its line at once, not when the other lane ends.
  echo "$(date '+%F %T') failed: the $1 lane of weight $W; the other lane goes on; read the last log in $LOG" >> "$LOG/status"
  return 1
}

maps() {  # maps <run A> <run B>: the pairs and the maps of two runs.
  step plain "pairs_$2" $PY explore/run_scratch_anchor.py pairs --anchor-weight "$W" --a "$1" --b "$2" --scenes 6000 --seed 7 --robot-pose free || fail "pairs_$2"
  step plain "align_$2" $PY explore/run_scratch_anchor.py align --anchor-weight "$W" --pairs "${1}__${2}.pt" || fail "align_$2"
}

for W in $WEIGHTS; do
  wtag=$(python3 -c "import sys; print(f'{float(sys.argv[1]):g}')" "$W") || exit 1
  RUNS=$DIR/w$wtag
  LOG=$RUNS/logs
  mkdir -p "$LOG"
  echo "$(date '+%F %T') start: weight $W, seeds $SEEDS, arms $ARMS, commit $(git rev-parse --short HEAD 2>/dev/null)" >> "$LOG/status"
  for a in $ARMS; do
    { pusher_lane "$a" || early pusher; } & p=$!
    { gripper_lane "$a" || early gripper; } & g=$!
    wait $p; rp=$?
    wait $g; rg=$?
    [ $rp -eq 0 ] && [ $rg -eq 0 ] || fail "a lane of weight $W, arm $a"
    for s in $SEEDS; do
      A="pusher_scratch_${a}_s${s}"
      for B in "gripper_scratch_${a}_s${s}" "side_gripper_scratch_${a}_s${s}"; do
        maps "$A" "$B"
        # The swap needs two runs that pass rule G1, as in the gate.
        if [ -f "$LOG/own_$A.rule_failed" ] || [ -f "$LOG/own_$B.rule_failed" ]; then
          echo "$(date '+%F %T') swap of $A and $B left out: a run failed rule G1" >> "$LOG/status"
          continue
        fi
        step plain "swap_${B}_ab" $PY explore/run_scratch_anchor.py swap --anchor-weight "$W" --donor "$A" --recipient "$B" --align "${A}__${B}.pt" $SWAP || fail "swap_${B}_ab"
        step plain "swap_${B}_ba" $PY explore/run_scratch_anchor.py swap --anchor-weight "$W" --donor "$B" --recipient "$A" --align "${A}__${B}.pt" $SWAP || fail "swap_${B}_ba"
      done
    done
    echo "$(date '+%F %T') arm $a done" >> "$LOG/status"
  done
  # The control: the first weights. They are the same in every arm and for every weight, so one arm is enough.
  a=${ARMS%% *}
  for s in $SEEDS; do
    A="pusher_scratch_${a}_s${s}_first"
    for B in "gripper_scratch_${a}_s${s}_first" "side_gripper_scratch_${a}_s${s}_first"; do maps "$A" "$B"; done
  done
  failed=$(cd "$LOG" && ls *.rule_failed 2>/dev/null | sed 's/\.rule_failed$//' | tr '\n' ' ')
  echo "$(date '+%F %T') all done; rule failures: ${failed:-none}" >> "$LOG/status"
done
