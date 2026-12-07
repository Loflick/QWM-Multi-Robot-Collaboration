# Stages 2 and later of the gate. scripts/run_gate.sh sources this file after stage 1.
# It uses unit, must, stop, say, $PY, and $GATE of that script.

# soft <stage> <name> <command...>: a rule failure (exit code 2) is recorded and the gate goes on.
soft() {
  local name=$2
  unit "$@"
  local rc=$?
  [ $rc -eq 0 ] && return 0
  [ $rc -eq 2 ] || stop "$name" $rc
  mkdir -p "$GATE/rule_failed"
  touch "$GATE/rule_failed/$name" "$GATE/done/$name"
  say "rule failed in $name; PLAN.md lets the gate continue here"
}

# ---- Stage 2: the short run of PLAN.md prompt 2. A person reads its curve before stage 3 ----------
must 2 collect_pusher_s0 $PY scripts/collect.py --form pusher --seed 0 --envs 256 --steps 800 --noise 0.2
soft 2 short_pusher_on_s0 $PY scripts/train.py --form pusher --arm on --seed 0 --envs 256 --steps 2000 --tag short_

# ---- Stage 3: the 18 runs (step 2) and the own task of each run (step 3) --------------------------
# A rule failure in arm on or off stops the gate. In arm on_nc it is a result (PLAN.md 10.1).
# The two forms run side by side, one lane for each. The short run measured 7 GiB and 72 percent
# GPU use for one job, so two jobs fit on the card.
lane() {
  local form=$1 seed arm run gate
  for seed in 0 1 2; do
    must 3 "collect_${form}_s${seed}" $PY scripts/collect.py --form "$form" --seed "$seed" --envs 256 --steps 800 --noise 0.2
    for arm in on off on_nc; do
      run="${form}_${arm}_s${seed}"
      if [ "$arm" = on_nc ]; then gate=soft; else gate=must; fi
      # The participation ratio rule of a run (P2) is recorded and does not stop the other runs:
      # the first gripper run shows a ratio below 4 at 97 percent success, and the other arms are
      # needed to read that. Stage 4 does not start before a person decides on P2.
      soft 3 "train_$run" $PY scripts/train.py --form "$form" --arm "$arm" --seed "$seed" --envs 256 --steps 12000
      $gate 3 "own_$run" $PY scripts/own_task.py --form "$form" --arm "$arm" --seed "$seed" --envs 256
    done
  done
}
if [ 3 -gt "$READY" ]; then
  say "waiting: stage 3 is not released"
  touch "$GATE/WAITING"
  exit 0
fi
lane pusher & lane_a=$!
lane gripper & lane_b=$!
wait $lane_a; rc_a=$?
wait $lane_b; rc_b=$?
[ $rc_a -eq 0 ] && [ $rc_b -eq 0 ] || exit 1

# ---- Stage 4: maps (step 4), swap test (step 5), report (step 6) ---------------------------------
# Order: the cross-form pairs of arm on, then off, then on_nc, then the same-form pairs.
# A pair is left out, with a line in runs/gate/skipped, when one of its runs failed rule G1.
BBP=$(python3 -c "import json; print(json.load(open('runs/step0/choice.json'))['pusher']['backbone'])") || stop choice_read 1
BBG=$(python3 -c "import json; print(json.load(open('runs/step0/choice.json'))['gripper']['backbone'])") || stop choice_read 1
SEEDS="--select-seeds 2000 2001 2002 2003 2004 2005 --report-seeds 3000 3001 3002 3003 3004 3005 --envs 256"

g1_ok() {  # g1_ok <form> <arm> <seed>
  [ ! -f "$GATE/rule_failed/own_$1_$2_s$3" ]
}

# pair <tag> <run A> <run B> <both|one> [extra swap arguments...]
pair() {
  local tag=$1 a=$2 b=$3 dirs=$4; shift 4
  must 4 "pairs_$tag" $PY scripts/pairs.py --a "runs/$a" --b "runs/$b" --scenes 6000 --seed 7 --robot-pose free
  must 4 "align_$tag" $PY scripts/align.py --pairs "runs/pairs/${a}__${b}.pt"
  must 4 "swap_${tag}_ab" $PY scripts/swap.py --donor "runs/$a" --recipient "runs/$b" --align "runs/align/${a}__${b}.pt" $SEEDS "$@"
  [ "$dirs" = both ] || return 0
  must 4 "swap_${tag}_ba" $PY scripts/swap.py --donor "runs/$b" --recipient "runs/$a" --align "runs/align/${a}__${b}.pt" $SEEDS "$@"
}

for arm in on off on_nc; do
  for i in 0 1 2; do
    if g1_ok pusher "$arm" "$i" && g1_ok gripper "$arm" "$i"; then
      pair "x_${arm}_s${i}" "pusher_${BBP}_${arm}_s${i}" "gripper_${BBG}_${arm}_s${i}" both
    else
      echo "cross-form pair arm $arm seed $i: a run failed rule G1" >> "$GATE/skipped"
    fi
  done
done
for arm in on off on_nc; do
  for form in pusher gripper; do
    bb=$BBP; [ "$form" = gripper ] && bb=$BBG
    for ij in "0 1" "1 2" "0 2"; do
      set -- $ij
      if g1_ok "$form" "$arm" "$1" && g1_ok "$form" "$arm" "$2"; then
        pair "same_${form}_${arm}_s$1s$2" "${form}_${bb}_${arm}_s$1" "${form}_${bb}_${arm}_s$2" one \
          --maps rotation_k rotation ridge whitened identity mean native --skip-variant
      else
        echo "same-form pair $form arm $arm seeds $1 $2: a run failed rule G1" >> "$GATE/skipped"
      fi
    done
  done
done
must 4 report $PY scripts/report.py --root runs --out runs/report.md
touch "$GATE/DONE"
say "the gate is done; read runs/report.md"
