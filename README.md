# c31-corner-gpu-certs

Source code, logs and results for computer-assisted lower bounds on the
Chvátal–Sankoff constants gamma_k (k-letter alphabets), using Zachary Frazier's
balanced corner automaton (see NOTICE for provenance and credit).

## What a certificate proves

A certificate is a set of canonical corner states s with integer potentials U(s) in [0, K],
closed under the automaton's successors, such that for every state s there is a move
(DOWN or RIGHT) with

    k * (U(s) + R)  <=  k * S * rew  +  sum_{b=0}^{k-1} U(succ_b(s))

with S = 2^30. This certifies gamma_k >= R/S. Lower bounds below are R/S truncated to
9 decimals. "Beats the listed value" means beats the value currently listed on the
teorth/optimizationproblems tables; asterisked upstream values still need
second-party verification, and so do ours.

## Components

| Directory | What it does |
|---|---|
| `corner_kary_csr/` | Rust low-memory solver (Frazier-derived). Elias-Fano index, optional precomputed successor table (`SUCC=1`), checkpointing, damping (`GDAMP`, `FORCE_PHASE`, `MAXIT2`). Writes KCRNCRT1 certificates. Used for k=4 W=14 (and the pending k=4 W=16, k=3 W=18). |
| `corner_kary_gen/` | Rust generator for k up to 16 (Frazier-derived), KCRNCRT1/KCRNCRT2 writer, `FORMAT.md`, drivers (`run14.sh`, `run_rung.sh`, `count14.sh`, `sweep.sh`, `sweep2.sh`), and `checker/`: patches to Frazier's C++ checker (alphabet up to 16; KCRNCRT2 with u64 ranks) plus the patched full source. |
| `corner_kary_bridge/` | Rust bridge: BFS state index with a key dump, then a GPU value iteration (`gpu_corner`), then Rust re-entry with `INIT_U` (warm start from GPU potentials) to repair and write the certificate. `bridge.sh K WHALF` runs the full chain including both checkers; `w14_steps12.sh` runs only steps 1-2 for W=14. |
| `gpu_corner/` | CUDA value iteration over the automaton (`gpu_corner.cu`), `build.py`, sweep scripts. |
| `verifier/` | Independent C++17 verifier (`verify_corner_independent.cpp`, `corner_core.hpp`) that shares no code with Frazier's checker; `raw_transition_audit.cpp` (1M raw configurations checked against an explicit LCS computation); `negative_controls.sh` + `kcert_corrupt.py` (corrupted certificates must be rejected). Result texts: `audit_result.txt`, `negctl_*.txt`, `verify_k4w6_result.txt`, `verify_k4w7_result.txt`. |
| `results/` | `results.json`, `SHA256SUMS.md`, and logs (`results/logs/`). |
| `reproduce_all.sh` | Builds everything and reproduces each certified row, then runs both checkers. |

Scripts originally ran pinned to specific cores with absolute paths of the development machine; here paths are relative to the
script directory and pinning is optional through `PIN="taskset -c A-B"`.
Scratch data goes to `/dev/shm/c31` (binaries must not live there; it is noexec on some hosts).

## Build

```
./reproduce_all.sh build        # does all of the below
(cd corner_kary_csr    && cargo build --release)
(cd corner_kary_gen    && cargo build --release)
(cd corner_kary_bridge && cargo build --release)
(cd verifier && ./build.sh)                     # g++ -O3 -fopenmp -std=c++17
(cd gpu_corner && python build.py)              # needs the `quench` helper module and nvcc; plain equivalent below
(cd gpu_corner && nvcc -O3 -std=c++17 -arch=sm_XX -Xcompiler -fopenmp,-O3 gpu_corner.cu -o gpu_corner)
```

Frazier's checker is built from his repository (https://github.com/zfrzr/chvatal-sankoff, tag
`corner-automata-2026`, `scripts/corner_automaton/checker/corner_kary_checker.cpp`). To get
the patched version from his source:

```
patch -p1 < corner_kary_gen/checker/corner_kary_checker_k16.patch        # k<=16, KCRNCRT1 only
patch -p1 < corner_kary_gen/checker/corner_kary_checker_k16_crt2.patch   # k<=16, KCRNCRT1 and KCRNCRT2
```

(run from the root of his repository; the crt2 patch applied to his checker reproduces
`corner_kary_gen/checker/corner_kary_checker_gen.cpp`, which `reproduce_all.sh` compiles.)

## Verification chain

Every certified row passes three independent layers:

1. Frazier's checker: unmodified where the format allows (KCRNCRT1, k<=4, w<=8); the patched version for larger k and for KCRNCRT2 (u64 ranks).
2. Our independent verifier (`verifier/`): its own LCS row step, canonicalization, exact 128-bit arithmetic, own SHA-256.
3. Validation of the verifier itself: negative controls (corrupted copies of real certificates must be rejected) and a raw-transition audit of 1M configurations against explicit LCS (`verifier/audit_result.txt`: 0 discrepancies).

Per-row records of which checks were run are in `results/logs/`. For k=4 W=14 only the
independent verifier output (`verifier/verify_k4w7_result.txt`) is archived here; the checker run
for that certificate is not recorded in the files copied here.

## Results

S = 2^30 = 1073741824. Full data in `results/results.json`, sums in `results/SHA256SUMS.md`.
"Listed" is the value on the teorth/optimizationproblems secondary/main table when checked.

| k | W | status | R | lower bound | states | format | listed | SHA-256 (verifier) |
|---|---|---|---|---|---|---|---|---|
| 4 | 14 | certified | 671754472 | 0.625620104 | 260436573 | KCRNCRT1 | Frazier 0.625620068* (R=671754434); ours is +38/2^30 | 2f6c8328e12b3ba7dda32a0a79d18f89e7267259c074806de433df538ca2d811 |
| 5 | 14 | certified | 618405618 | 0.575935112 | 921887010 | KCRNCRT1 | 0.566171 | d31f1755bdce7b2f337aabb1cf7ee3a7506a94b1631cebb0067ed5a6b52946e8 |
| 5 | 12 | certified | 612790778 | 0.570705885 | 25824979 | KCRNCRT1 | 0.566171 | 7cb60bc17c430c60422efeab23f777867e43cb262c8ec2c4788e8e13e5a7fcdb |
| 5 | 12 | certified (earlier, superseded) | 612790748 | 0.570705857 | 25824979 | KCRNCRT1 | 0.566171 | 22a97091b5e46996764b8a5153e63ffaeeef5628993a824b915339c4b3f8352f |
| 6 | 12 | certified | 570278095 | 0.531112863 | 37709109 | KCRNCRT1 | 0.528363 | 1d5fc381efcc3dd648c53028f5387955f61bf365f9cbb598618f3fc142c85e5c |
| 7 | 12 | certified | 535436801 | 0.498664380 | 42523798 | KCRNCRT1 | 0.497491 | 06606c87599808ccdfed299da7d1a76c21a66b868ed5485bffd96071c9f4e7dd |
| 4 | 16 | **pending** | | | | | | pass 1 done; pass 2 (GDAMP=0.1 FORCE_PHASE=2 MAXIT2=200) and checks running; pre-repair R=675550095 |
| 8 | 14 | **pending** | | | | | 0.471558 | bridge pipeline, VBITS=28 |
| 3 | 18 | **pending** | | | | | 0.695551819* | corner_kary_csr, SUCC=1, GDAMP=0.1 |
| 9 | 14 | **pending** | | | | | 0.449317 | bridge |
| 10 | 14 | **pending** | | | | | 0.429937 | bridge |
| 11 | 14 | **pending** | | | | | 0.412857 | bridge |
| 12 | 14 | **pending** | | | | | 0.397570 | bridge |
| 13 | 14 | **pending** | | | | | 0.383797 | bridge |
| 14 | 14 | **pending** | | | | | 0.371281 | bridge |

Pending rows are in progress; nothing is claimed for them. The pipelines per row:
k=4 W=14 `corner_kary_csr`; k=5 W=14 `corner_kary_gen/run14.sh` (corner-kary-gen4: SUCC=1, MAXIT=100);
k=5,6,7 W=12 `corner_kary_gen/sweep2.sh` (SUCC=1, MAXIT=100); the earlier k=5 W=12 certificate
came from `sweep.sh` (no SUCC, MAXIT=80). The sweep logs are `results/logs/results.txt`
(`sweep.sh`) and `results/logs/gen/results_succ.txt` (`sweep2.sh`).

## Certificates are not archived

Certificates range up to ~41 GB and are not stored. They are reproduced from source with
`reproduce_all.sh <row>` (resource needs per row are listed in the script header; some pending
rows need up to ~220 GB RAM and ~60 GB of `/dev/shm`).

The multithreaded Gauss-Seidel solver is not bit-deterministic. A reproduction may produce a
different certificate and a different SHA-256, but should reach at least the stated R. Any
certificate that passes both checkers is a valid proof of its stated bound; the SHA-256 values
above identify the specific certificates we verified, not a canonical output.
