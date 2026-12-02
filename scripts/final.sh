#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
P="$ROOT/.venv/bin/python"; [ -x "$P" ] || P="$ROOT/.venv/Scripts/python.exe"
S="$ROOT/scripts"
SIM="${SIM:-mjlab}"; SEEDS="${SEEDS:-0 1 2}"; BATCHES="${BATCHES:-6}"
PER_SEED_DATA="${PER_SEED_DATA:-0}"; COOL="${COOL:-900}"; SMOKE="${SMOKE:-0}"
if [ "$SIM" = mjlab ]; then STEPS="${STEPS:-24000}"; else STEPS="${STEPS:-12000}"; fi
export QWM_SIM="$SIM"

EVAL=(--envs 256 --batches "$BATCHES" --lcb 2.0)
COLLECT=(--envs 256 --steps 800)
TRAIN=(--obs belief --n-step 5 --steps "$STEPS")
if [ "$SMOKE" = 1 ]; then
  EVAL=(--envs 16 --batches 2 --lcb 2.0); COLLECT=(--envs 16 --steps 40)
  TRAIN=(--obs belief --n-step 5 --steps 60 --envs 16 --eval-every 30 --eval-envs 16)
  SEEDS="0"; COOL=0
fi

dir_of() { if [ "$SMOKE" = 1 ]; then echo "runs/final_smoke"; else echo "runs/final_${SIM}_s$1"; fi; }
stamp() { echo "== $(date +%H:%M:%S) $*"; }
run() {
  local out="$1" log="$2"; shift 2
  if [ -e "$out" ]; then stamp "skip $out"; return; fi
  stamp "$*"; "$@" > "$log" 2>&1 || { echo "FAILED, see $log"; exit 1; }
}

SHARED_DATA="$ROOT/$(dir_of 0)/data/offline.pt"
for seed in $SEEDS; do
  D="$ROOT/$(dir_of "$seed")"; mkdir -p "$D/results/logs" "$D/data" "$D/checkpoints"
  cd "$D"
  if [ "$PER_SEED_DATA" = 1 ] || [ "$seed" = 0 ]; then
    DATA="$D/data/offline.pt"
    run "$DATA" results/logs/collect.log $P $S/collect_offline.py "${COLLECT[@]}" --seed "$seed" --out "$DATA"
  else
    DATA="$SHARED_DATA"
    [ -e "$DATA" ] || { echo "seed $seed needs the seed 0 buffer $DATA; run seed 0 first or set PER_SEED_DATA=1"; exit 1; }
  fi
  CK=checkpoints/belief_best.pt
  if [ ! -e "$CK" ]; then
    run "$CK" results/logs/train_belief.log $P $S/train.py "${TRAIN[@]}" --seed "$seed" --offline "$DATA" --out belief
    [ "$COOL" -gt 0 ] && { stamp "cooling $COOL s"; sleep "$COOL"; }
  fi
  run results/h2.json results/logs/h2.log $P $S/sweep.py --ckpt $CK --which h2 --h2-baselines mean sample "${EVAL[@]}"
  run results/h3.json results/logs/h3.log $P $S/sweep.py --ckpt $CK --which h3 "${EVAL[@]}"
  run results/h4.json results/logs/h4.log $P $S/sweep.py --ckpt $CK --which h4 "${EVAL[@]}"
  run results/episodes.json results/logs/record.log $P $S/record_episodes.py --ckpt $CK --out results/episodes.json
  run figures/viewer.html results/logs/viewer.log $P "$ROOT/viewer/build.py" results/episodes.json --out figures/viewer.html
  cd "$ROOT"
done
if [ "$SMOKE" = 1 ]; then
  run runs/final_smoke/analysis.md runs/final_smoke/results/logs/analysis.log \
      $P $S/analyze_final.py --runs runs/final_smoke --out runs/final_smoke/analysis.md
else
  stamp "analysis"; $P $S/analyze_final.py --runs $(for s in $SEEDS; do dir_of "$s"; done) --out "runs/final_${SIM}_analysis.md"
fi
stamp "done"
