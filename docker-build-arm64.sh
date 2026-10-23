#!/usr/bin/env bash
# Build the arm64 tgbot binary inside an arm64 container (QEMU binfmt).
#
# The toolchain image contains only the toolchain; the repo (including the
# in-tree langchaingo copy under pkg/langchaingo) is bind-mounted at /work at
# run time, so the image does not need rebuilding on every source change.
#
# First-time setup on an amd64 host (registers QEMU for arm64):
#   docker run --privileged --rm tonistiigi/binfmt --install arm64

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${REPO_ROOT}/bin/arm64"
CACHE_DIR="${REPO_ROOT}/.docker/arm64-gocache"
IMAGE="tgbot-arm64-builder:latest"

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

docker run --privileged --rm tonistiigi/binfmt --install arm64

echo "==> building toolchain image (arm64)"
docker build --platform linux/arm64 -t "${IMAGE}" -f Dockerfile.arm64 "${REPO_ROOT}"

echo "==> compiling tgbot (arm64, native in container)"
docker run --rm --platform linux/arm64 \
    -v "${REPO_ROOT}:/work" \
    -v "${OUT_DIR}:/out" \
    -v "${CACHE_DIR}:/tmp/gocache" \
    "${IMAGE}"

echo "==> done: ${OUT_DIR}/tgbot"
file "${OUT_DIR}/tgbot"
