#!/usr/bin/env bash
# The pivot of NEXT.md section 4, started without a person at the keyboard.
# 1. Wait until both pilots (run_ft.sh, run_scratch.sh) and their trainers have ended and the GPU is free.
# 2. Experiment A: explore/run_anchor.sh (seed 0, both weights, arms on and off).
# 3. Experiment B: explore/noise_key.py on the cross-form pairs of the gate (seed 0) and on the new pairs.
# The state is in explore/runs_anchor/pivot_status. A second start continues: the job scripts skip
# finished steps, and a pairs file that has its noise key table is not computed again.
#
# WARNING: the machine cannot be recovered at present after an out-of-memory event. So this script
# starts nothing while another job holds GPU memory.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="uv run --locked python"
OUT=explore/runs_anchor
STATUS=$OUT/pivot_status
FREE_MIB=4000          # start only when less than this much GPU memory is in use
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }

alive() {  # alive <pid file>: true when the job of the pid file still runs
  [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null
}
busy() {
  alive explore/runs_ft/run_ft.pid && return 0
  alive explore/runs_scratch/run_scratch.pid && return 0
  pgrep -f "explore/train_(finetune|scratch)\.py" > /dev/null && return 0
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) || return 0   # no reading: wait
  [ "$used" -ge "$FREE_MIB" ]
}

say "pivot waits for the pilots and a free GPU"
while busy; do sleep 120; done
say "pilots ended and the GPU is free; experiment A starts"

explore/run_anchor.sh > "$OUT/run_anchor.out" 2>&1
say "experiment A: run_anchor.sh exit $?"

mkdir -p explore/out/noise_key
for f in runs/pairs/pusher_dinov2_on_s0__gripper_siglip_on_s0.pt runs/pairs/pusher_dinov2_off_s0__gripper_siglip_off_s0.pt \
         "$OUT"/w*/pairs/*.pt; do
  [ -f "$f" ] || continue
  stem=$(basename "$f" .pt)
  case "$f" in "$OUT"/*) tag=$(basename "$(dirname "$(dirname "$f")")")_ ;; *) tag=gate_ ;; esac
  dir=explore/out/noise_key/${tag%_}
  [ -f "$dir/$stem.json" ] && continue
  CUDA_VISIBLE_DEVICES="" $PY explore/noise_key.py --pairs "$f" --out-dir "$dir" > "$OUT/noise_key_${tag}${stem}.log" 2>&1
  say "experiment B: $tag$stem exit $?"
done
say "pivot done"
