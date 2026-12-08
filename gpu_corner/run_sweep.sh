#!/bin/bash
# runs the full rung list sequentially; logs to logs/k{K}_w{W}.log
cd "$(dirname "$0")"; mkdir -p logs
for kw in "2 3" "2 4" "2 5" "2 6" "2 7" "3 4" "3 5" "3 6" "3 7" "4 4" "4 5" "4 6" "5 4" "5 5" "5 6" "6 4" "6 5" "6 6" "7 4" "7 5" "7 6" "8 4" "8 5" "8 6"; do
  set -- $kw
  echo "== $(date -u +%FT%TZ) k=$1 w=$2 GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
  ${PIN:-} ./gpu_corner $1 $2 --tol 1e-9 --maxsweeps 30000 --maxsec 1800 --threads 16 --cap-gib 4 > logs/k$1_w$2.log 2>&1
  echo "exit=$? $(grep -E '^CERT' logs/k$1_w$2.log | cut -c1-200)"
done
