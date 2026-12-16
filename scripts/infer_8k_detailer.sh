#!/usr/bin/env bash
# 4k raw VAE latent(s) → Detailer pad / one-step residual / crop → optional 3strip PNG.
# Detailer ~12GB; 8192 decode ~118–128GB (H200). Decode runs in a fresh process
# so the Detailer CUDA context cannot fragment the card.
#
#   LATENT=path/to/x_4k.npy bash scripts/infer_8k_detailer.sh
#   LATENT_DIR=dir_of_npy SKIP_DECODE=1 bash scripts/infer_8k_detailer.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${PANOVA_FLUX_PATH:-}" && -e "${ROOT}/weights/flux2_klein_9b" ]]; then
  export PANOVA_FLUX_PATH="${ROOT}/weights/flux2_klein_9b"
fi
PY="${PY:-python3}"
OUT="${OUT:-${ROOT}/outputs/detailer}"
CFG="${CFG:-${ROOT}/configs/infer_8k_detailer.yaml}"
CKPT="${PANOVA_DETAILER:-${PANOVA_8K_DETAILER:-${ROOT}/weights/detailer/detailer.pt}}"

test -s "${CKPT}"
test -s "${CFG}"
mkdir -p "${OUT}"

ARGS=(--out "${OUT}" --config "${CFG}" --checkpoint "${CKPT}" --skip-decode)
if [[ -n "${LATENT:-}" ]]; then
  ARGS+=(--latent "${LATENT}")
elif [[ -n "${LATENT_DIR:-}" ]]; then
  ARGS+=(--latent-dir "${LATENT_DIR}")
else
  echo "set LATENT=... or LATENT_DIR=..." >&2
  exit 1
fi

"${PY}" -u "${ROOT}/infer/detailer_8k_from_latent.py" "${ARGS[@]}" "$@"

if [[ "${SKIP_DECODE:-0}" == "1" ]]; then
  exit 0
fi

# Fresh process for 3strip decode (must not share the Detailer process CUDA allocator).
# Unset LATENT so a caller-provided 4k path cannot override latents8k.
env -u LATENT \
  LATENT_DIR="${OUT}/latents8k" OUT="${OUT}/png_8k" CFG="${CFG}" \
  bash "${ROOT}/scripts/decode_8k_latent.sh"
