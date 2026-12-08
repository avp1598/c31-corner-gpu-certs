#!/bin/bash
# usage: run14.sh K MODE   MODE=count|solve   (W=14, w=7). index saved at $S/kKw14/idx
D="$(cd "$(dirname "$0")" && pwd)"; S=/dev/shm/c31/kgen
K=$1; MODE=$2; T=k${K}w14; mkdir -p $S/$T $D/logs
avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -lt 110 ] && { echo "LOW MEM $avail"; exit 3; }
export THREADS=24 MAXIT=${MAXIT:-100} WORK_DIR=$S/$T/bfs PARTS=${PARTS:-256} INDEX=$S/$T/idx CKPT=$S/$T/ckpt CERT=$S/$T/$T.kcert SUCC=1
[ "$MODE" = count ] && export COUNT_ONLY=1
SECONDS=0
${PIN:-} $D/bin/corner-kary-gen4 $K 7 30 > $D/logs/${T}_$MODE.out 2> $D/logs/${T}_$MODE.err
echo "WALL_SECONDS=$SECONDS" >> $D/logs/${T}_$MODE.out
