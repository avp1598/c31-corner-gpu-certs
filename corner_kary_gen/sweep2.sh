#!/bin/bash
# usage: sweep.sh "K w" "K w" ...   -- solve, checker, record results to logs/results_succ.txt
D="$(cd "$(dirname "$0")" && pwd)"; S=/dev/shm/c31/kgen
declare -A TAB=([5]=0.566171 [6]=0.528363 [7]=0.497491 [8]=0.471558 [9]=0.449317 [10]=0.429937 [11]=0.412857 [12]=0.397570 [13]=0.383797 [14]=0.371281 [15]=0.359845)
for a in "$@"; do set -- $a; K=$1; w=$2; W=$((2*w)); T=k${K}w${W}
  avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -lt 150 ] && { echo "LOW MEM $avail, skipping $T" >> $D/logs/results_succ.txt; continue; }
  SUCC=1 MAXIT=100 $D/run_rung.sh $K $w $D/bin/corner-kary-gen3
  line=$(grep CERTIFIED $D/logs/$T.out)
  sha=$(sha256sum $S/$T/$T.kcert | cut -d' ' -f1)
  chk=$(OMP_NUM_THREADS=16 ${PIN:-} $D/bin/corner_kary_checker_gen2 $S/$T/$T.kcert 2>&1 | tail -1)
  rate=$(echo "$line" | sed 's/.*rate=\([0-9.]*\).*/\1/')
  beats=$(python3 -c "print('YES margin=%.9f'%(float('$rate')-${TAB[$K]}) if float('$rate')>${TAB[$K]} else 'no (%.9f)'%(float('$rate')-${TAB[$K]}))")
  ver=$(${PIN:-} $D/bin/verify_corner_independent $S/$T/$T.kcert --threads 16 2>&1 | grep -E "^PASS|FAIL|bad magic" | head -1)
  sz=$(stat -c %s $S/$T/$T.kcert)
  echo "$T | $line | $(grep WALL $D/logs/$T.out) | sha=$sha | size=$sz | CHECK: $chk | VERIFIER: $ver | table=${TAB[$K]} beats=$beats" >> $D/logs/results_succ.txt
  case "$beats" in YES*) echo "KEPT $S/$T/$T.kcert" >> $D/logs/results_succ.txt;; *) rm -rf $S/$T;; esac
done
echo SWEEP_DONE >> $D/logs/results_succ.txt
