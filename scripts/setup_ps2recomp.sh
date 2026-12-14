#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/third_party/PS2Recomp"

if [ ! -d "${TARGET_DIR}/.git" ]; then
  mkdir -p "${ROOT_DIR}/third_party"
  git clone --recursive https://github.com/ran-j/PS2Recomp.git "${TARGET_DIR}"
fi

cmake -S "${TARGET_DIR}" -B "${TARGET_DIR}/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS2X_BUILD_STUDIO=OFF -DPS2X_BUILD_TEST=OFF -DCMAKE_CXX_FLAGS="-msse4.1 -fno-strict-aliasing"
cmake --build "${TARGET_DIR}/build" --target ps2_recomp ps2_analyzer ps2_runtime
git -C "${TARGET_DIR}" rev-parse HEAD
