#!/usr/bin/env bash
# Obstacle experiment, docs/obstacles.md. Writes runs/obst_<sim>_<setting>_s<seed>/.
# Usage: bash scripts/obstacles.sh            (2d, seeds 0 1 2, every setting)
#        SIM=mjlab bash scripts/obstacles.sh
#        SMOKE=1 bash scripts/obstacles.sh    (minutes; runs/obst_smoke_*)
#        ZS_CKPT=results/run0/final_mjlab_s0/checkpoints/belief_best.pt SIM=mjlab bash scripts/obstacles.sh
# Every step skips when its output exists, so a rerun resumes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
P="$ROOT/.venv/bin/python"; [ -x "$P" ] || P="$ROOT/.venv/Scripts/python.exe"
S="$ROOT/scripts"
SIM="${SIM:-2d}"; SEEDS="${SEEDS:-0 1 2}"; BATCHES="${BATCHES:-6}"; SMOKE="${SMOKE:-0}"
# name:QWM_ENV_OPTS, space separated. "none:" is the obstacle free control.
SETTINGS="${SETTINGS:-none: walls2:num_walls=2 walls4:num_walls=4 rough:num_rough=1 rough_hard:num_rough=1,rough_mult=2.0 mixed:num_walls=2,num_rough=1}"
BLIND="${BLIND:-mixed}"   # settings that also train a blind agent (O3)
ZS_CKPT="${ZS_CKPT:-}"    # obstacle free checkpoint for O4
case "$ZS_CKPT" in ""|/*|?:*) ;; *) ZS_CKPT="$ROOT/$ZS_CKPT" ;; esac
if [ "$SIM" = mjlab ]; then STEPS="${STEPS:-24000}"; else STEPS="${STEPS:-12000}"; fi
export QWM_SIM="$SIM"

EVAL=(--envs 256 --batches "$BATCHES" --lcb 2.0)
COLLECT=(--envs 256 --steps 800)
TRAIN=(--obs belief --n-step 5 --steps "$STEPS")
TAG="$SIM"
if [ "$SMOKE" = 1 ]; then
  EVAL=(--envs 16 --batches 1 --lcb 2.0); COLLECT=(--envs 16 --steps 40)
  TRAIN=(--obs belief --n-step 5 --steps 60 --envs 16 --eval-every 30 --eval-envs 16)
  SEEDS="0"; TAG="smoke_$SIM"
fi

stamp() { echo "== $(date +%H:%M:%S) $*"; }
run() {
  local out="$1" log="$2"; shift 2
  if [ -e "$out" ]; then stamp "skip $out"; return; fi
  stamp "$*"; "$@" > "$log" 2>&1 || { echo "FAILED, see $log"; exit 1; }
}

# Expand the blind settings.
ALL="$SETTINGS"
for b in $BLIND; do
  for s in $SETTINGS; do
    [ "${s%%:*}" = "$b" ] && ALL="$ALL ${b}_blind:${s#*:},obstacle_sense=false"
  done
done

for item in $ALL; do
  name="${item%%:*}"; opts="${item#*:}"
  export QWM_ENV_OPTS="$opts"
  for seed in $SEEDS; do
    D="$ROOT/runs/obst_${TAG}_${name}_s${seed}"; mkdir -p "$D/results/logs" "$D/data" "$D/checkpoints"
    cd "$D"
    # One offline buffer per setting, from seed 0.
    DATA="$ROOT/runs/obst_${TAG}_${name}_s0/data/offline.pt"
    run "$DATA" results/logs/collect.log $P $S/collect_offline.py "${COLLECT[@]}" --seed 0 --out "$DATA"
    CK=checkpoints/belief_best.pt
    run "$CK" results/logs/train_belief.log $P $S/train.py "${TRAIN[@]}" --seed "$seed" --offline "$DATA" --out belief
    run results/obst.json results/logs/obst.log $P $S/sweep.py --ckpt $CK --which obst "${EVAL[@]}"
    cd "$ROOT"
  done
done

if [ -n "$ZS_CKPT" ]; then
  D="$ROOT/runs/obst_${TAG}_zeroshot"; mkdir -p "$D/results/logs"; cd "$D"
  for item in $SETTINGS; do
    name="${item%%:*}"; opts="${item#*:}"
    export QWM_ENV_OPTS="$opts,obstacle_sense=false"
    run "results/obst_${name}.json" "results/logs/obst_${name}.log" \
        $P $S/sweep.py --ckpt "$ZS_CKPT" --which obst --tag "_${name}" "${EVAL[@]}"
  done
  cd "$ROOT"
fi

unset QWM_ENV_OPTS
stamp "analysis"
$P $S/analyze_obstacles.py --root runs --sim "$TAG" --out "runs/obst_${TAG}_analysis.md"
stamp "done"
