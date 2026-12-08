#!/bin/bash
# Reproduce certified rows of results/results.json from source and run both checkers.
#
#   ./reproduce_all.sh build            build everything (no solver runs)
#   ./reproduce_all.sh k4w14            one flag per certified row (see below)
#   ./reproduce_all.sh k5w14 k5w12 ...  several rows, run sequentially
#
# Row            Peak RAM (solver)   /dev/shm scratch   Wall time (original run)
#   k4w14        ~4 GB (~10 GB with SUCC=1)  ~3 GB      ~50 min
#   k5w12        ~2 GB                       ~1 GB      ~2 min  (SUCC=1)
#   k6w12        ~3 GB                       ~1 GB      ~3 min
#   k7w12        ~4 GB                       ~1 GB      ~4 min
#   k5w14        ~40 GB (needs >=110 GB MemAvailable, enforced by run14.sh)
#                                            ~20 GB (TODO(verify): estimate; cert alone is 6 GB)   ~65 min solve + ~16 min check
# Pending rows (k4w16, k8w14, k3w18, k9..k14 w14) are intentionally not offered here; they
# need up to ~220 GB RAM and ~60 GB /dev/shm and are not yet finished/verified.
#
# Solvers are multithreaded Gauss-Seidel and NOT bit-deterministic: a rerun can give a
# different certificate and SHA-256. It should reach at least the R in the table; the
# checkers decide whether the certificate is valid. Solver stdout/stderr go to logs/.
#
# Optional env: PIN="taskset -c 0-15"  (CPU pinning, used by the original runs)
#               SHM=/dev/shm/c31        (scratch root; must be large, not noexec-sensitive for data)
#               THREADS=N
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
export PATH="$PATH:$HOME/.cargo/bin"
SHM=${SHM:-/dev/shm/c31}
mkdir -p logs "$SHM"
GEN=$ROOT/corner_kary_gen

build() {
  for c in corner_kary_csr corner_kary_gen corner_kary_bridge; do
    (cd $c && cargo build --release) || return 1
  done
  mkdir -p $GEN/bin
  # the sweep/run scripts refer to these binary names; they are all the same current source
  # TODO(verify): the original bin/ held several historical builds (gen, gen2, gen3, gen4)
  for n in corner-kary-gen corner-kary-gen3 corner-kary-gen4; do cp $GEN/target/release/corner-kary-gen $GEN/bin/$n; done
  # Frazier-derived checker (patched for k<=16 and KCRNCRT2); see NOTICE
  g++ -O3 -march=native -fopenmp -std=c++17 -w -o $GEN/bin/corner_kary_checker_gen2 $GEN/checker/corner_kary_checker_gen.cpp || return 1
  cp $GEN/bin/corner_kary_checker_gen2 $GEN/bin/corner_kary_checker_gen
  # independent verifier + raw-transition audit
  (cd verifier && ./build.sh) || return 1
  cp verifier/bin/verify_corner_independent $GEN/bin/
  # GPU solver (only needed for the bridge pipeline; nvcc required). build.py needs the
  # `quench` python helper from the surrounding project; plain nvcc equivalent:
  if command -v nvcc >/dev/null; then
    ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)}
    (cd gpu_corner && nvcc -O3 -std=c++17 -arch=sm_${ARCH:-80} -Xcompiler -fopenmp,-O3 gpu_corner.cu -o gpu_corner) \
      || echo "WARN: gpu_corner build failed (only needed for bridge rows)"
  else echo "WARN: nvcc not found; skipping gpu_corner (only needed for bridge rows)"; fi
}

# check_cert CERT : patched Frazier checker + independent verifier (+ upstream unmodified checker if UPSTREAM_CHECKER is set)
check_cert() {
  local c=$1 th=${THREADS:-16}
  echo "sha256: $(sha256sum "$c" | cut -d' ' -f1)"
  OMP_NUM_THREADS=$th $GEN/bin/corner_kary_checker_gen2 "$c" 2>&1 | tail -1
  $ROOT/verifier/bin/verify_corner_independent "$c" --threads $th 2>&1 | grep -E '^PASS|^FAIL|sha256|gamma'
  if [ -n "${UPSTREAM_CHECKER:-}" ]; then   # unmodified upstream binary, valid for KCRNCRT1 with k<=4, w<=8 only
    OMP_NUM_THREADS=$th "$UPSTREAM_CHECKER" "$c" 2>&1 | tail -1
  fi
}

k4w14() {
  # Low-memory Frazier-derived solver. Original run (log: ~48 min, ~3.3 GB RSS) used INDEX/CKPT/CERT and defaults otherwise.
  # TODO(verify): THREADS/MAXIT of the original run are not recorded; the original log shows no "SUCC table" line,
  # i.e. it appears to have been run without SUCC=1. SUCC=1 is used here as the task description states (faster; needs ~6 GB more RAM).
  local d=$SHM/k4w14; mkdir -p $d
  ( cd corner_kary_csr && SUCC=${SUCC:-1} THREADS=${THREADS:-16} INDEX=$d/idx CKPT=$d/ckpt CERT=$d/k4w14.kcert WORK_DIR=$d/bfs \
      ${PIN:-} ./target/release/corner-kary-csr 4 7 30 1e-8 > $ROOT/logs/k4w14.out 2> $ROOT/logs/k4w14.err )
  check_cert $d/k4w14.kcert
}

k5w14() {
  # exact recipe of the original run: count (BFS+index) then solve, SUCC=1, THREADS=24, MAXIT=100, corner-kary-gen4
  $GEN/run14.sh 5 count && $GEN/run14.sh 5 solve || return 1
  check_cert $SHM/kgen/k5w14/k5w14.kcert
}

sweep2_row() {   # k w ; recipe of corner_kary_gen/sweep2.sh (SUCC=1 MAXIT=100); also runs both checkers itself
  $GEN/sweep2.sh "$1 $2" || return 1
  check_cert $SHM/kgen/k$1w$((2*$2))/k$1w$((2*$2)).kcert
}
k5w12() { sweep2_row 5 6; }
k6w12() { sweep2_row 6 6; }
k7w12() { sweep2_row 7 6; }
# NOTE: sweep2.sh deletes the cert directory if the rate does not beat its built-in table value
# (k=5: 0.566171, k=6: 0.528363, k=7: 0.497491). Reproductions at these W do beat it.

[ $# -ge 1 ] || { sed -n '2,20p' "$0"; exit 1; }
for a in "$@"; do
  case $a in
    build) build || { echo "BUILD FAILED"; exit 1; };;
    k4w14|k5w14|k5w12|k6w12|k7w12) echo "=== $a $(date -u +%FT%TZ)"; $a;;
    *) echo "unknown flag $a"; exit 2;;
  esac
done
