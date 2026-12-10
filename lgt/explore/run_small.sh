#!/usr/bin/env bash
# The test of NEXT.md section 4.8: the robots of the gate train again with a world latent of few
# free directions, with and without the Gaussian anchor. For each configuration, one after the
# other: two lanes (pusher, gripper) train each arm and seed with the train arguments of the gate
# and run the own task. Then, for each arm and seed: the pairs, the maps, and the swap test in
# both directions. A finished step does not run again, so a second start continues. The job stops
# at the first failure that is not a rule failure. It is explore/run_anchor.sh with one more loop value.
#
# Environment: CONFIGS (default "4:0.005 4:0 8:0.005 8:0"; each entry is <rank>:<anchor weight>),
# SEEDS (default "0"), ARMS (default "on").
# Files: explore/runs_small/r<R>_w<W>/; status and marks in explore/runs_small/r<R>_w<W>/logs/.
# The last line of each status file is "all done", with the list of rule failures, or a failure line.
# Only one copy of this job runs at a time: two copies would train the same run twice on one GPU.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p explore/runs_small
exec 8> explore/runs_small/run_small.lock
flock -n 8 || { echo "another run_small.sh holds explore/runs_small/run_small.lock; this start ends." >&2; exit 1; }
# With setsid this shell leads its process group. Then `kill -- -$(cat explore/runs_small/job.pid)` stops the job with all its trainings.
if [ "$(ps -o pgid= -p $$ | tr -d ' ')" = "$$" ]; then
  echo $$ > explore/runs_small/job.pid
else
  : > explore/runs_small/job.pid
  echo "this job was started without setsid, so job.pid is empty. To stop it, stop its processes by name." >&2
fi
export PYTHONPATH=src
PY="uv run --locked python"
CONFIGS=${CONFIGS:-4:0.005 4:0 8:0.005 8:0}
SEEDS=${SEEDS:-0}
ARMS=${ARMS:-on}
SWAP="--select-seeds 2000 2001 2002 2003 2004 2005 --report-seeds 3000 3001 3002 3003 3004 3005 --envs 256 --skip-variant"
BBP=$(python3 -c "import json; print(json.load(open('runs/step0/choice.json'))['pusher']['backbone'])") || exit 1
BBG=$(python3 -c "import json; print(json.load(open('runs/step0/choice.json'))['gripper']['backbone'])") || exit 1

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

early() {  # early <lane>: a lane that fails writes its line at once, not when the other lane ends.
  echo "$(date '+%F %T') failed: the $1 lane of $TAG; the other lane goes on; read the last log in $LOG" >> "$LOG/status"
  return 1
}

run() {  # run <name> <arguments of the script...>: one script through the launcher, with the rank and the weight of this configuration.
  local name=$1; shift
  $PY explore/run_small.py "$name" --rank "$R" --anchor-weight "$W" "$@"
}

lane() {  # lane <form> <backbone>: train, then the own task, for each seed and arm.
  local f=$1 bb=$2 s a r
  for s in $SEEDS; do
    for a in $ARMS; do
      r="${f}_${bb}_${a}_s${s}"
      step rule "train_$r" run train --form "$f" --arm "$a" --seed "$s" --envs 256 --steps 12000 || return 1
      step rule "own_$r" run own_task --form "$f" --arm "$a" --seed "$s" --envs 256 || return 1
    done
  done
}

for C in $CONFIGS; do
  R=${C%%:*}; W=${C#*:}
  case "$C" in *:*) ;; *) echo "CONFIGS entry '$C' must be <rank>:<anchor weight>." >&2; exit 1 ;; esac
  TAG=$(python3 -c "import sys; print(f'r{int(sys.argv[1])}_w{float(sys.argv[2]):g}')" "$R" "$W") || { echo "CONFIGS entry '$C' must be <rank>:<anchor weight>." >&2; exit 1; }
  LOG=explore/runs_small/$TAG/logs
  mkdir -p "$LOG"
  { lane pusher "$BBP" || early pusher; } & p=$!
  { lane gripper "$BBG" || early gripper; } & g=$!
  wait $p; rp=$?
  wait $g; rg=$?
  [ $rp -eq 0 ] && [ $rg -eq 0 ] || fail "a lane of $TAG"
  for a in $ARMS; do
    for s in $SEEDS; do
      A="pusher_${BBP}_${a}_s${s}"; B="gripper_${BBG}_${a}_s${s}"; tag="${a}_s${s}"
      step plain "pairs_$tag" run pairs --a "$A" --b "$B" --scenes 6000 --seed 7 --robot-pose free || fail "pairs_$tag"
      step plain "align_$tag" run align --pairs "${A}__${B}.pt" || fail "align_$tag"
      # The swap needs two runs that pass rule G1, as in the gate.
      if [ -f "$LOG/own_$A.rule_failed" ] || [ -f "$LOG/own_$B.rule_failed" ]; then
        echo "$(date '+%F %T') swap of $A and $B left out: a run failed rule G1" >> "$LOG/status"
        continue
      fi
      step plain "swap_${tag}_ab" run swap --donor "$A" --recipient "$B" --align "${A}__${B}.pt" $SWAP || fail "swap_${tag}_ab"
      step plain "swap_${tag}_ba" run swap --donor "$B" --recipient "$A" --align "${A}__${B}.pt" $SWAP || fail "swap_${tag}_ba"
    done
  done
  failed=$(cd "$LOG" && ls *.rule_failed 2>/dev/null | sed 's/\.rule_failed$//' | tr '\n' ' ')
  echo "$(date '+%F %T') all done; rule failures: ${failed:-none}" >> "$LOG/status"
done
echo "$(date '+%F %T') job done" >> explore/runs_small/job_status
