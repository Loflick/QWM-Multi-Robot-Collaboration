#!/usr/bin/env bash
# Print the result lines of one job folder, from its logs. It reads only.
#   bash explore/summary.sh explore/runs_scratch_anchor/w0.005      (experiment C)
#   bash explore/summary.sh explore/runs_anchor/w0.005              (experiment A)
# Sections: the last status lines, then for each step the lines that hold a result.
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=${1:?usage: bash explore/summary.sh <folder of one weight, for example explore/runs_scratch_anchor/w0.005>}/logs
[ -d "$LOG" ] || { echo "$LOG does not exist. Give the folder that holds logs/." >&2; exit 1; }
echo "== status (last 4 lines)"; tail -n 4 "$LOG/status"
part() {  # part <prefix> <pattern>: the lines of each log of one step kind that match the pattern.
  local f
  for f in "$LOG"/"$1"_*.log; do
    [ -f "$f" ] || continue
    echo "== $(basename "$f" .log)"
    if [ "$1" = train ]; then   # the last row of the curve: is the anchor term near its floor of 0.63?
      grep -E "^step=" "$f" | tail -n 1 | grep -oE "(step|anchor|eval_success|participation)=[^ ]+" | tr '\n' ' '; echo
    fi
    grep -E "$2" "$f" | cut -c1-400
  done
}
part train "^done:"
part own "^(mean|sample|search):|rule G1"
part align "shared directions|position read"
part swap "^(search|mean):"
