#!/usr/bin/env bash
# Cron entry point, once a minute: start the gate when the GPU is free.
#
# It starts scripts/run_gate.sh when all of these hold:
#   - no gate runs (the gate holds a lock on runs/gate/lock for as long as it runs);
#   - runs/gate/STOPPED, runs/gate/DONE, and runs/gate/WAITING do not exist;
#   - the GPU is idle in three checks in a row: the highest of five utilization samples is below
#     MAX_UTIL percent, and at least MIN_FREE_MIB of memory are free.
# It never stops or changes a process of another job. It writes one line to runs/gate/watch.log
# when its state changes, and the current state to runs/gate/watch_status.
set -u
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
LGT="$(cd "$(dirname "$0")/.." && pwd)"
GATE="$LGT/runs/gate"
MAX_UTIL=15
MIN_FREE_MIB=5000
NEED_CHECKS=3
mkdir -p "$GATE"

note() {  # write the state; log it only when it changes
  local old; old=$(cat "$GATE/watch_status" 2>/dev/null | cut -d' ' -f3-)
  echo "$(date '+%F %T') $*" > "$GATE/watch_status"
  [ "$old" = "$*" ] || echo "$(date '+%F %T') $*" >> "$GATE/watch.log"
}

flock -n "$GATE/lock" true || { note "the gate runs"; exit 0; }
[ -f "$GATE/STOPPED" ] && { note "the gate stopped at a failure; see runs/gate/STOPPED"; exit 0; }
[ -f "$GATE/DONE" ] && { note "the gate is done"; exit 0; }
if [ -f "$GATE/WAITING" ]; then
  # runs/gate/release_after_wait holds a stage number that a person approved in advance.
  if [ -f "$GATE/release_after_wait" ]; then
    cat "$GATE/release_after_wait" > "$GATE/ready_stage"
    rm -f "$GATE/release_after_wait" "$GATE/WAITING"
    note "released stage $(cat "$GATE/ready_stage"), as approved in advance"
  else
    note "the released stages are done; the next stage is not released"
    exit 0
  fi
fi

util=0
for _ in 1 2 3 4 5; do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
  case "$u" in ''|*[!0-9]*) note "nvidia-smi gave no utilization value"; exit 1;; esac
  [ "$u" -gt "$util" ] && util=$u
  sleep 2
done
read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ',')
free=$((total - used))

count=$(cat "$GATE/idle_count" 2>/dev/null || echo 0)
if [ "$util" -lt "$MAX_UTIL" ] && [ "$free" -ge "$MIN_FREE_MIB" ]; then
  count=$((count + 1))
else
  count=0
fi
echo "$count" > "$GATE/idle_count"

if [ "$count" -lt "$NEED_CHECKS" ]; then
  if [ "$util" -ge "$MAX_UTIL" ]; then
    note "waiting: the GPU is busy with another job"
  elif [ "$free" -lt "$MIN_FREE_MIB" ]; then
    note "waiting: the GPU is idle, but another process holds its memory (less than $MIN_FREE_MIB MiB free)"
  else
    note "the GPU looks idle; confirming"
  fi
  exit 0
fi

echo 0 > "$GATE/idle_count"
note "the GPU is free (utilization $util percent, $free MiB free); starting scripts/run_gate.sh"
cd "$LGT" || exit 1
setsid nohup flock -n "$GATE/lock" "$LGT/scripts/run_gate.sh" >> "$GATE/gate.log" 2>&1 < /dev/null &
