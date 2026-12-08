#!/bin/bash
D="$(cd "$(dirname "$0")" && pwd)"
for K in 5 6 7 8; do
  COUNT_ONLY=1 PARTS=256 $D/run_rung.sh $K 7 $D/bin/corner-kary-gen3 &
  while pgrep -f "corner-kary-gen3 $K 7" >/dev/null; do
    sz=$(du -sm /dev/shm/c31/kgen/k${K}w14 2>/dev/null | cut -f1)
    if [ "${sz:-0}" -gt 8500 ]; then pkill -f "corner-kary-gen3 $K 7"; echo "ABORT k=$K scratch ${sz}MB" >> $D/logs/count14.txt; fi
    sleep 5
  done; wait
  echo "k=$K: $(grep -h 'COUNT_ONLY done' $D/logs/k${K}w14_count.err) $(grep -h 'level' $D/logs/k${K}w14_count.err | tail -1)" >> $D/logs/count14.txt
done
echo DONE >> $D/logs/count14.txt
