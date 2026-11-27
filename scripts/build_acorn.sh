
#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export OPENBLAS_NUM_THREADS=1

echo "Building ACORN static library..."

cmake --build third_party/acorn/build \
    --target faiss \
    --parallel 4

echo "Building ACORN benchmark executable..."

g++ -std=c++11 -O3 -DNDEBUG -fopenmp \
    -Ithird_party/acorn \
    cpp/acorn_benchmark.cpp \
    third_party/acorn/build/faiss/libfaiss.a \
    -L/ucrt64/lib \
    -lopenblas \
    -lz \
    -o third_party/acorn/build/acorn_benchmark.exe

echo "ACORN benchmark built successfully."
