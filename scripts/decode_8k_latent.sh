#!/usr/bin/env bash
# Decode existing 8k raw VAE latent(s) → 8192x4096 PNG (3strip 256/128 bf16).
# Peak ~118–128GB — run on H200.
#
#   LATENT=path/to/x_8k.npy bash scripts/decode_8k_latent.sh
#   LATENT_DIR=dir_of_8k_npy bash scripts/decode_8k_latent.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
# Must be set before Python/CUDA starts (Stage B peak ~128GB reserved on H200).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${PANOVA_FLUX_PATH:-}" && -e "${ROOT}/weights/flux2_klein_9b" ]]; then
  export PANOVA_FLUX_PATH="${ROOT}/weights/flux2_klein_9b"
fi
PY="${PY:-python3}"
OUT="${OUT:-${ROOT}/outputs/decode_8k}"
CFG="${CFG:-${ROOT}/configs/infer_8k_detailer.yaml}"

mkdir -p "${OUT}"
ARGS=(--out "${OUT}" --config "${CFG}" --skip-existing)
if [[ -n "${LATENT:-}" ]]; then
  ARGS+=(--latent "${LATENT}")
elif [[ -n "${LATENT_DIR:-}" ]]; then
  ARGS+=(--latent-dir "${LATENT_DIR}")
else
  echo "set LATENT=... or LATENT_DIR=..." >&2
  exit 1
fi

exec "${PY}" -u "${ROOT}/infer/decode_8k_latent.py" "${ARGS[@]}" "$@"
