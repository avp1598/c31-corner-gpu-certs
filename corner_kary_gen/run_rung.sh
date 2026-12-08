#!/bin/bash
# usage: run_rung.sh K WHALF [BIN]   (env: COUNT_ONLY, MAXIT, KEEP_CERT, TAG)
set -u
D="$(cd "$(dirname "$0")" && pwd)"
K=$1; w=$2; BIN=${3:-$D/bin/corner-kary-gen}
W=$((2*w)); S=/dev/shm/c31/kgen; T=k${K}w${W}
mkdir -p $S/$T $D/logs
export THREADS=16 MAXIT=${MAXIT:-80} SUCC=${SUCC:-0} WORK_DIR=$S/$T/bfs CERT=$S/$T/$T.kcert
[ "${COUNT_ONLY:-0}" = 1 ] && export COUNT_ONLY=1 && T=${T}_count
SECONDS=0; ${PIN:-} $BIN $K $w 30 > $D/logs/$T.out 2> $D/logs/$T.err
rm -rf $S/k${K}w${W}/bfs
echo "WALL_SECONDS=$SECONDS" >> $D/logs/$T.out
