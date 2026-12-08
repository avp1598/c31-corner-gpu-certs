#!/bin/bash
cd "$(dirname "$0")"
for k in 9 10 11 12 13; do
  echo "== k=$k $(date -u +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) avail=$(free -g | awk '/Mem:/{print $7}')GiB"
  ${PIN:-} ./gpu_corner $k 6 --tol 1e-9 --maxsweeps 30000 --maxsec 3000 --threads 8 --cap-gib 12 --reserve-gib 6 > logs/k${k}_w6.log 2>&1
  grep -E "^states|gpu free|^CERT|^SUMMARY" logs/k${k}_w6.log | cut -c1-330
done
