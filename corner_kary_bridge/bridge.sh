#!/bin/bash
# bridge.sh K WHALF  -- Rust BFS index -> DUMP_DKEYS -> gpu_corner (GPU VI) -> INIT_U -> KCRNCRT cert -> checker + verifier
# env: SUCC=1 (CPU succ table in cert phase), VBITS (default 28; 24 = Frazier default), MAXIT (default 20), NOVERIFY_GPU=1 (skip gpu_corner's own int128 check)
#      MAXIT/SKIP_REPAIR (W>=14 default 0/1, else 4/0), FMT=A|B (auto B if A needs >64 bits)
#      THREADS (default 8), CAPGIB (GPU cap, default 8), KEEP=1 (keep big intermediates), WORK (default /dev/shm/c31/bridge)
set -u
K=$1; W=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; T=$(dirname "$HERE")
THREADS=${THREADS:-8}; VBITS=${VBITS:-28}; if [ "$W" -ge 7 ]; then MAXIT=${MAXIT:-0}; SKIP_REPAIR=${SKIP_REPAIR:-1}; else MAXIT=${MAXIT:-4}; SKIP_REPAIR=${SKIP_REPAIR:-0}; fi; WORK=${WORK:-/dev/shm/c31/bridge}  # W>=14: CPU sweeps cost ~1h each, GPU potentials already near-optimal
CAPGIB=${CAPGIB:-8}; R=$WORK/k${K}w${W}; LOG=$HERE/logs; mkdir -p "$R" "$LOG"
export THREADS RAYON_NUM_THREADS=$THREADS OMP_NUM_THREADS=$THREADS PATH=$PATH:$HOME/.cargo/bin
BR=$HERE/target/release/corner-kary-bridge; GC=$T/gpu_corner/gpu_corner
CHK=$T/corner_kary_gen/bin/corner_kary_checker_gen2; VER=$T/verifier/bin/verify_corner_independent
L=$LOG/k${K}w${W}; t0=$(date +%s)
echo "avail RAM GiB: $(free -g | awk '/Mem:/{print $7}')  VRAM used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
echo "[1/4] BFS index + DUMP_DKEYS"
B=1; while [ $((1<<B)) -lt $K ]; do B=$((B+1)); done
FMT=${FMT:-A}; [ $((2*W*(B+1))) -gt 64 ] && FMT=B   # format B (Rust slot order keys) is auto-selected when format A needs >64 bits
echo "key format $FMT"
DUMP_FMT=$FMT WORK_DIR=$R/bfs INDEX=$R/idx DUMP_DKEYS=$R/dkeys.bin ${PIN:-} "$BR" $K $W > $L.1_dump.out 2> $L.1_dump.err || { echo FAIL step1; exit 1; }
rm -rf $R/bfs
echo "[2/4] GPU VI"
VF=""; { [ "${NOVERIFY_GPU:-0}" = 1 ] || [ $FMT = B ]; } && VF="--no-verify"
${PIN:-} "$GC" $K $W --fmt $FMT --keys-in $R/dkeys.bin --u-out $R/u.bin --tol 1e-9 --maxsweeps 30000 --maxsec 7200 --threads $THREADS --cap-gib $CAPGIB --reserve-gib 6 $VF > $L.2_gpu.out 2>&1 || { echo FAIL step2; exit 1; }
LO=$(grep '^lo=' $R/u.bin.meta | cut -d= -f2)
[ "${KEEP:-0}" = 1 ] || rm -f $R/dkeys.bin
echo "[3/4] Rust INIT_U + phase2 + repair + cert (SUCC=${SUCC:-0}, VBITS=$VBITS)"
SKIP_REPAIR=$SKIP_REPAIR SUCC=${SUCC:-0} VBITS=$VBITS MAXIT=$MAXIT INIT_U=$R/u.bin INIT_G=$LO INDEX=$R/idx CERT=$R/cert.kcert \
  ${PIN:-} "$BR" $K $W 30 1e-9 > $L.3_cert.out 2> $L.3_cert.err || { echo FAIL step3; exit 1; }
[ "${KEEP:-0}" = 1 ] || rm -f $R/u.bin
RSS=$(grep -o "rss=[0-9.]* GB" $L.3_cert.out | head -1)
echo "[4/4] checker + verifier"
$CHK $R/cert.kcert > $L.4_checker.out 2>&1; CR=$?
$VER $R/cert.kcert --threads $THREADS > $L.5_verifier.out 2>&1; VR=$?
SHA=$(sha256sum $R/cert.kcert | cut -d' ' -f1)
echo "RESULT k=$K W=$((2*W)) $(grep CERTIFIED $L.3_cert.out | sed 's/(elapsed.*//') checker_rc=$CR verifier_rc=$VR sha256=$SHA rust_$RSS wall=$(( $(date +%s)-t0 ))s cert=$R/cert.kcert"
echo "  checker: $(tail -2 $L.4_checker.out | tr '\n' ' ')"; echo "  verifier: $(tail -3 $L.5_verifier.out | tr '\n' ' ')"
