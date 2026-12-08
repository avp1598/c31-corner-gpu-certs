#!/bin/bash
# Steps 1-2 of bridge.sh for one W>=14 rung (BFS index + format-B key dump, then GPU VI). Step 3 (cert) runs separately
# once /dev/shm has room. Usage: w14_steps12.sh K WHALF   env THREADS (12), CAPGIB (60)
set -u
K=$1; W=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; T=$(dirname "$HERE")
THREADS=${THREADS:-12}; CAPGIB=${CAPGIB:-60}; WORK=${WORK:-/dev/shm/c31/bridge}; R=$WORK/k${K}w${W}; LOG=$HERE/logs; mkdir -p "$R" "$LOG"
export RAYON_NUM_THREADS=$THREADS OMP_NUM_THREADS=$THREADS
BR=$HERE/target/release/corner-kary-bridge; GC=$T/gpu_corner/gpu_corner; L=$LOG/k${K}w${W}; t0=$(date +%s)
echo "start $(date -u) avail RAM GiB: $(free -g | awk '/Mem:/{print $7}') shm free: $(df --output=avail -BG /dev/shm | tail -1) VRAM used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
echo "[1/2] BFS index + DUMP_DKEYS (format B)"
DUMP_FMT=B WORK_DIR=$R/bfs INDEX=$R/idx DUMP_DKEYS=$R/dkeys.bin "$BR" $K $W > $L.1_dump.out 2> $L.1_dump.err || { echo FAIL step1; exit 1; }
rm -rf $R/bfs
echo "step1 done $(( $(date +%s)-t0 ))s; $(grep -h 'COUNT\|states' $L.1_dump.err | tail -2 | tr '\n' ' ')"
echo "[2/2] GPU VI  VRAM used before: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
"$GC" $K $W --fmt B --keys-in $R/dkeys.bin --u-out $R/u.bin --tol 1e-9 --maxsweeps 30000 --maxsec 7200 --threads $THREADS --cap-gib $CAPGIB --reserve-gib 6 --no-verify > $L.2_gpu.out 2>&1 || { echo FAIL step2; exit 1; }
rm -f $R/dkeys.bin
echo "step2 done $(( $(date +%s)-t0 ))s; $(grep -E 'SUMMARY|converged|lo=' $L.2_gpu.out | tail -2 | tr '\n' ' ')"
echo "u.bin ready: $(ls -la $R/u.bin) ; meta: $(cat $R/u.bin.meta | tr '\n' ' ')"
