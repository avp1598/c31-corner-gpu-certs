#!/bin/bash
# Builds both tools into ./bin (binaries cannot live in /dev/shm: noexec).
cd "$(dirname "$0")" && mkdir -p bin
g++ -O3 -march=native -fopenmp -std=c++17 -pthread -w -o bin/verify_corner_independent verify_corner_independent.cpp &&
g++ -O3 -march=native -fopenmp -std=c++17 -w -o bin/raw_transition_audit raw_transition_audit.cpp && echo built
# usage afterwards:  bin/verify_corner_independent CERT [--threads 16] [--brute 2000] [--full-slack]
#   (sha256 is computed by the tool's own SHA-256 implementation; cross-check with: sha256sum CERT)
