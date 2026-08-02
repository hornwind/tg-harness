#!/usr/bin/env bash
# Build the arm64 tgbot binary inside an arm64 container (QEMU binfmt).
#
# Why not plain `docker build`: go.mod replaces github.com/tmc/langchaingo with
# a directory outside the repo (LANGCHAIN_FORK below), so the source and the
# fork are bind-mounted at run time instead of COPY'd.
#
# First-time setup on an amd64 host (registers QEMU for arm64):
#   docker run --privileged --rm tonistiigi/binfmt --install arm64

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANGCHAIN_FORK="${HOME}/git/github/langchaingo"
OUT_DIR="${REPO_ROOT}/bin/arm64"
CACHE_DIR="${REPO_ROOT}/.docker/arm64-gocache"
IMAGE="tgbot-arm64-builder:latest"

if [ ! -d "${LANGCHAIN_FORK}" ]; then
    echo "langchaingo fork not found at ${LANGCHAIN_FORK}" >&2
    echo "update LANGCHAIN_FORK in this script to match the go.mod replace path" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

docker run --privileged --rm tonistiigi/binfmt --install arm64

echo "==> building toolchain image (arm64)"
docker build --platform linux/arm64 -t "${IMAGE}" -f Dockerfile.arm64 "${REPO_ROOT}"

echo "==> compiling tgbot (arm64, native in container)"
docker run --rm --platform linux/arm64 \
    -v "${REPO_ROOT}:/work" \
    -v "${LANGCHAIN_FORK}:/langchaingo:ro" \
    -v "${OUT_DIR}:/out" \
    -v "${CACHE_DIR}:/tmp/gocache" \
    "${IMAGE}"

echo "==> done: ${OUT_DIR}/tgbot"
file "${OUT_DIR}/tgbot"
