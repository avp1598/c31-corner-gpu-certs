#!/bin/bash
# negative_controls.sh CERT [THREADS]  -- corrupt COPIES of CERT (under /dev/shm/c31/verifier/neg) and require REJECTION.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
V="$HERE/bin/verify_corner_independent"; T="$HERE/kcert_corrupt.py"
CERT="$1"; TH="${2:-16}"
NEG=/dev/shm/c31/verifier/neg; mkdir -p "$NEG"
tag=$(basename "$CERT" .kcert); fails=0
run() { "$V" "$1" --threads "$TH" --no-sha --quiet 2>&1; }
verdict() {  # name file expect_reject
  local out rc; out=$(run "$2"); rc=$?
  if [ $rc -ne 0 ] && echo "$out" | grep -q '^FAIL'; then echo "  [$1] rejected = PASS   ($(echo "$out" | grep -m1 '^FAIL' | cut -c1-110))"
  else echo "  [$1] NOT REJECTED = FAIL"; fails=$((fails+1)); fi
  rm -f "$2"
}
echo "== negative controls on $CERT"
base=$("$V" "$CERT" --threads "$TH" --no-sha --quiet --full-slack --list-tight 1 --slack-le 1000000000000 2>&1) 
echo "$base" | grep -E '^PASS|minimum slack' | sed 's/^/  original: /'
echo "$base" | grep -q '^PASS' || { echo "  original does not PASS; abort"; exit 3; }
MS=$(echo "$base" | sed -n 's/.*minimum slack.*: \([0-9-]*\).*/\1/p'); K=$(echo "$base" | sed -n 's/^PASS [^ ]* k=\([0-9]*\) .*/\1/p')
# a state attaining the minimum slack (exact), with a successor that has raw>0
LST=$("$V" "$CERT" --threads "$TH" --no-sha --quiet --full-slack --list-tight 4000 --slack-le "$MS" 2>&1 | grep '^TIGHT')
SLOT=$(echo "$LST" | head -1 | sed 's/.*slot=\([0-9]*\) .*/\1/')
echo "  min-slack state: $(echo "$LST" | head -1)"
# (a1) +1 raw potential on the min-slack state
python3 "$T" raw-plus1 "$CERT" $NEG/${tag}_a1.kcert "$SLOT"; verdict "a1 +1 raw at min-slack state slot $SLOT" $NEG/${tag}_a1.kcert
# (a2) -1 raw on a successor of a min-slack state (scan listed states for a successor with raw>0)
done_a2=0
while read -r line && [ $done_a2 -eq 0 ]; do
  for sc in $(echo "$line" | sed 's/.*succ=//' | tr ',' ' '); do
    if python3 "$T" raw-minus1 "$CERT" $NEG/${tag}_a2.kcert "$sc" 2>/dev/null; then
      verdict "a2 -1 raw at successor slot $sc of min-slack state" $NEG/${tag}_a2.kcert; done_a2=1; break; fi
  done
done <<< "$LST"
[ $done_a2 -eq 0 ] && echo "  [a2] could not find successor with raw>0 (skipped)"
# (b) R -> R+t, t = floor(minslack/k)+1 is the smallest violating shift; R+1 reported separately; R+t-1 must still PASS
python3 "$T" R-plus "$CERT" $NEG/${tag}_b1.kcert 1; verdict "b header R -> R+1 (min slack $MS, k=$K)" $NEG/${tag}_b1.kcert
t=$(( MS / K + 1 ))
if [ $t -gt 1 ]; then python3 "$T" R-plus "$CERT" $NEG/${tag}_bt.kcert $t; verdict "b' R -> R+$t" $NEG/${tag}_bt.kcert; fi
if [ $((t-1)) -ge 1 ]; then python3 "$T" R-plus "$CERT" $NEG/${tag}_bs.kcert $((t-1)); o=$(run $NEG/${tag}_bs.kcert | head -1 | cut -c1-12); echo "  [b-sharp] R -> R+$((t-1)) (largest non-violating shift): $o (expected PASS: shows R is sharp for this potential)"; rm -f $NEG/${tag}_bs.kcert; fi
# (c) start state removed / altered
python3 "$T" delete-start "$CERT" $NEG/${tag}_c1.kcert; verdict "c1 start state (0^w,1^w) deleted" $NEG/${tag}_c1.kcert
python3 "$T" alter-start "$CERT" $NEG/${tag}_c2.kcert; verdict "c2 start state entry str_rank altered" $NEG/${tag}_c2.kcert
# (d) swap two str_ranks
python3 "$T" swap-sr "$CERT" $NEG/${tag}_d1.kcert; verdict "d1 swap two adjacent str_ranks in a bucket" $NEG/${tag}_d1.kcert
python3 "$T" swap-pot "$CERT" $NEG/${tag}_d2.kcert "$SLOT"; verdict "d2 swap potentials (str_rank<->potential mispairing) of min-slack state with larger state" $NEG/${tag}_d2.kcert
echo "== $CERT: $fails negative control(s) NOT rejected"
exit $fails
