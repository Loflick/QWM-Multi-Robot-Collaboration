#!/usr/bin/env bash
# Build the test brains `mix_902_<tag>.pt` of `WEIGHTS.md` 6.29 to 6.46 again. Each file is 3 GB, and `mix.py` writes one
# in about a minute on the CPU from the unchanged brain and the saved students. The folder of the students has
# `frozen_902_r0` to `r5`, `frozen_903_r0`, `frozen_900_r0`, and `still1823_902_r1` and `r2`.
#
#   bash mixes_902.sh <unchanged brain> <folder of the students> <out folder> <tag> [<tag> ...]
#   bash mixes_902.sh                  (lists the tags)
#
# The script skips a file that exists. It stops at the first build that fails.
set -u
PY=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")" && pwd)

layers() { local i; for i in $(seq "$1" "$2"); do printf 'layer%02d ' "$i"; done; }
except() { local i; for i in $(seq 0 23); do { [ "$i" -lt "$1" ] || [ "$i" -gt "$2" ]; } && printf 'layer%02d ' "$i"; done; }
REST="embed_tokens state head norm"

# block <low|mid|top>: the layer groups of a block.
# `toprest` is the last block with the four small groups, for the design of `WEIGHTS.md` 6.50.
block() { case $1 in low) layers 0 5 ;; mid) layers 6 17 ;; top) layers 18 23 ;; toprest) layers 18 23; echo "$REST" ;; esac; }

# recipe <tag>: print "<base> | <students> | <options of mix.py>". B is the unchanged brain, R<N> is frozen_902_r<N>,
# O903 and O900 are the students of rooms 903 and 900, S<N> is still1823_902_r<N>.
recipe() {
  if [[ $1 =~ ^(r[0-9]+|o90[03])(low|mid|top|toprest)_in_(r[0-9]+|o90[03])$ ]]; then   # a trade: the receiver with one block of the giver
    local giver=${BASH_REMATCH[1]} part=${BASH_REMATCH[2]} receiver=${BASH_REMATCH[3]}
    echo "${receiver^^} | ${giver^^} | --only $(block "$part")"; return 0
  fi
  case $1 in
    mean5)          echo "B | R1 R2 R3 R4 R5 |" ;;
    mean5_scale18)  echo "B | R1 R2 R3 R4 R5 | --scale 1.8" ;;
    r1_drop_embed)  echo "B | R1 | --only state head norm $(layers 0 23)" ;;
    r1_drop_state)  echo "B | R1 | --only embed_tokens head norm $(layers 0 23)" ;;
    r1_drop_head)   echo "B | R1 | --only embed_tokens state $(layers 0 23)" ;;
    r1_drop_l00_23) echo "B | R1 | --only $REST" ;;
    r3_drop_l00_23) echo "B | R3 | --only $REST" ;;
    r[1-5]_drop_l[0-9][0-9]_[0-9][0-9])   # a block: the student without the change of the layers FIRST to LAST
      local run=${1:1:1} first=$((10#${1:9:2})) last=$((10#${1:12:2}))
      echo "B | R$run | --only $REST $(except $first $last)" ;;
    still[12]_drop_l[0-9][0-9]_[0-9][0-9])   # a run of 6.39 without the change of the layers FIRST to LAST
      local run=${1:5:1} first=$((10#${1:13:2})) last=$((10#${1:16:2}))
      echo "B | S$run | --only $REST $(except $first $last)" ;;
    o90[03]_drop_l[0-9][0-9]_[0-9][0-9])   # the student of room 903 or 900 without the change of the layers FIRST to LAST
      local room=${1:1:3} first=$((10#${1:11:2})) last=$((10#${1:14:2}))
      echo "B | O$room | --only $REST $(except $first $last)" ;;
    r1_drop_l[0-9][0-9])                  # one layer
      local one=$((10#${1:9:2}))
      echo "B | R1 | --only $REST $(except $one $one)" ;;
    *) return 1 ;;
  esac
}

TAGS="mean5 mean5_scale18 r1_drop_embed r1_drop_state r1_drop_head r1_drop_l00_23 r1_drop_l00_11 r1_drop_l12_23
r1_drop_l00_05 r1_drop_l06_11 r1_drop_l12_17 r1_drop_l18_23 r1_drop_l00_17 r1_drop_l06_23 r1_drop_l06_17
r3_drop_l00_05 r3_drop_l18_23 r3_drop_l00_23 r1low_in_r3 r3low_in_r1
$(for i in 0 1 2 3 4 5 18 19 20 21 22 23; do printf 'r1_drop_l%02d ' $i; done)
r1mid_in_r3 r1top_in_r3 r1low_in_r4 r1mid_in_r4 r1top_in_r4 r1low_in_r0 r1mid_in_r0 r1top_in_r0 r3mid_in_r4
o903low_in_r3 o903mid_in_r3 o903top_in_r3 o900low_in_r3 o900mid_in_r3 o900top_in_r3 o903mid_in_r4
r3low_in_o903 r3low_in_o900 o900low_in_o903 o903low_in_o900
r3mid_in_o900 r3top_in_o900 r3toprest_in_o900 o900toprest_in_r3
r1_drop_l20_21 r1_drop_l19_21 r1_drop_l02_03 r1_drop_l01_03
o903_drop_l06_23 o900_drop_l06_23 r3_drop_l06_17 r1_drop_l22_23 r1_drop_l18_19
r3mid_in_r2 r3mid_in_r5 r1mid_in_r2 r1mid_in_r5 r2mid_in_r1 r2mid_in_r3 r2mid_in_r5 r5mid_in_r1 r5mid_in_r2 r5mid_in_r3
r3top_in_r1 r2top_in_r1 r5top_in_r1
r2_drop_l06_17 r5_drop_l06_17 r2mid_in_r4 r5mid_in_r4
r1mid_in_r8 r1mid_in_r9 r7mid_in_r4 r7mid_in_r5 r7mid_in_r8 r7mid_in_r9 r10mid_in_r4 r10mid_in_r5 r10mid_in_r8 r10mid_in_r9
r11mid_in_r4 r11mid_in_r5 r11mid_in_r8 r11mid_in_r9 r3mid_in_r8 r3mid_in_r9
still1_drop_l00_05 still1_drop_l06_11 still1_drop_l12_17 still2_drop_l00_05 still2_drop_l06_11 still2_drop_l12_17"

if [ $# -lt 4 ]; then
  echo "Use: bash mixes_902.sh <unchanged brain> <folder of the students> <out folder> <tag> [<tag> ...]"
  echo "Tags:"; echo "$TAGS" | tr ' ' '\n' | sed '/^$/d; s/^/  /'
  exit 2
fi
base=$1 students=$2 out=$3; shift 3
[ -f "$base" ] || { echo "The unchanged brain $base does not exist. Nothing ran."; exit 1; }
[ -d "$out" ] || { echo "The out folder $out does not exist. Nothing ran. Make the folder and start again."; exit 1; }

path() {
  case $1 in
    B) echo "$base" ;;
    R[0-9]|R1[01]) echo "$students/frozen_902_r${1#R}.pt" ;;
    O90[03]) echo "$students/frozen_${1#O}_r0.pt" ;;
    S[12]) echo "$students/still1823_902_r${1#S}.pt" ;;
  esac
}

for tag in "$@"; do
  line=$(recipe "$tag") || { echo "The tag $tag is not known. The script stops. Start it with no option for the list."; exit 1; }
  IFS='|' read -r from runs options <<< "$line"
  file=$out/mix_902_$tag.pt
  [ -e "$file" ] && { echo "skip $tag: $file exists"; continue; }
  sources=""
  for name in $from $runs; do
    [ -f "$(path "$name")" ] || { echo "The source $(path "$name") of $tag does not exist. The script stops."; exit 1; }
  done
  for name in $runs; do sources="$sources $(path "$name")"; done
  # shellcheck disable=SC2086  # the options and the sources are lists of words
  (cd "$HERE" && CUDA_VISIBLE_DEVICES= "$PY" mix.py --load "$(path $from)" --weights $sources $options --out "$file") \
    || { echo "The build of $tag failed. The script stops. Read the message of mix.py above."; exit 1; }
  echo "built $file"
done
