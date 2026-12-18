#!/usr/bin/env bash
# Reproduce the frozen RBA benchmark & verification for Faster-TransMorph.
#
# Usage:
#   ASSETS=/path/to/transmorph_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh [time|check|final]
#
# Expected layout under $ASSETS:
#   $ASSETS/env/bin/python                      (Python 3.11 + PyTorch 2.8.0+cu128 + TransMorph deps)
#   $ASSETS/data/IXI_unzip/IXI_data/atlas.pkl
#   $ASSETS/data/IXI_unzip/IXI_data/Train/
#   $ASSETS/data/IXI_unzip/IXI_data/Val/
set -euo pipefail

MODE="${1:-check}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ASSETS:?Please set ASSETS=/path/to/transmorph_assets}"

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/repro_ws}"
REF_COMMIT="6357a1d7fc44c36db9b1d1ccaa372409253142cf"
OPT_REF="${OPT_REF:-rba-final-verified}"

mkdir -p "${WORK_DIR}/targets"

# 1. Materialize reference (upstream 6357a1d7) and candidate (rba-final-verified / dc02661) trees
if [ ! -d "${WORK_DIR}/targets/reference/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/targets/reference"
  git -C "${WORK_DIR}/targets/reference" checkout --detach "${REF_COMMIT}"
fi

if [ ! -d "${WORK_DIR}/transmorph/.git" ]; then
  git clone --no-checkout "${REPO_ROOT}" "${WORK_DIR}/transmorph"
  git -C "${WORK_DIR}/transmorph" checkout --detach "${OPT_REF}"
fi

# 2. Copy frozen judge & calibration assets into workspace root.
# NOTE: bench/bench.py uses Path(__file__).resolve().parent.parent as ROOT,
# so bench/ must be a real directory inside WORK_DIR (not a symlink back to
# REPO_ROOT, which would make bench.py look for <repo>/targets/reference).
for d in bench numerics task; do
  if [ -L "${WORK_DIR}/${d}" ]; then
    echo "[reproduce] ERROR: ${WORK_DIR}/${d} is a legacy symlink from an older run." >&2
    echo "[reproduce] Please remove it or run with a fresh WORK_DIR=/path/to/new_ws." >&2
    exit 1
  fi
  mkdir -p "${WORK_DIR}/${d}"
  cp -a "${REPO_ROOT}/${d}/." "${WORK_DIR}/${d}/"
done
cp -f "${REPO_ROOT}/configs/r9_decoder_cuda.json" "${WORK_DIR}/r9_decoder_cuda.json"

PYTHON="${ASSETS}/env/bin/python"
export ASSETS

cd "${WORK_DIR}"
echo "[reproduce] WORK_DIR=${WORK_DIR}"
echo "[reproduce] ASSETS=${ASSETS}"
echo "[reproduce] MODE=${MODE}"

case "${MODE}" in
  time)
    "${PYTHON}" bench/bench.py time --tree transmorph --config r9_decoder_cuda.json --out runs/repro_time
    ;;
  check)
    "${PYTHON}" bench/bench.py check --tree transmorph --config r9_decoder_cuda.json --out runs/repro_check
    ;;
  final)
    touch "${WORK_DIR}/task/final-evaluation"
    trap 'mv -f "${WORK_DIR}/task/final-evaluation" "${WORK_DIR}/task/.final-evaluation.done" 2>/dev/null || true' EXIT
    "${PYTHON}" bench/bench.py check --final --tree transmorph --config r9_decoder_cuda.json --out runs/repro_final
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected: time | check | final)" >&2
    exit 1
    ;;
esac
