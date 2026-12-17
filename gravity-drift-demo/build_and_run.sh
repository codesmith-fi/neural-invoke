#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

BUILD_ONLY=0
if [[ "${1:-}" == "--build-only" ]]; then
    BUILD_ONLY=1
fi

CMAKE_ARGS=(
    -S "${SCRIPT_DIR}"
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
)
if [[ -n "${THENGINE_DIR:-}" ]]; then
    CMAKE_ARGS+=(-DTHENGINE_DIR="${THENGINE_DIR}")
fi
if [[ -n "${THENGINE_FETCH_SDL:-}" ]]; then
    CMAKE_ARGS+=(-DTHENGINE_FETCH_SDL="${THENGINE_FETCH_SDL}")
fi
if command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
fi

echo "==> Configuring & building Unexpected Gravity Drift (Rust core + thengine)..."
cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --parallel "$(nproc)"

EXE_DIR="${BUILD_DIR}/view-thengine"
echo ""
echo "Build complete: ${EXE_DIR}/gravity-drift-demo"

if [[ "${BUILD_ONLY}" -eq 0 ]]; then
    echo "==> Launching Unexpected Gravity Drift..."
    cd "${EXE_DIR}"
    exec ./gravity-drift-demo
fi
