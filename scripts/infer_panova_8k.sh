#!/usr/bin/env bash
# Demo: Panova 50-step 4k latent → Detailer → 3strip PNG (serial unload).
# Peaks: ~47GB (4k) / ~12GB (Detailer) / ~118–128GB (8192 decode; H200).
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova_8k.sh
#   SKIP_DECODE=1 bash scripts/infer_panova_8k.sh   # stop after 8k latents on 80GB
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${PANOVA_FLUX_PATH:-}" && -e "${ROOT}/weights/flux2_klein_9b" ]]; then
  export PANOVA_FLUX_PATH="${ROOT}/weights/flux2_klein_9b"
fi
PY="${PY:-python3}"
JOBS="${JOBS:-${ROOT}/examples/prompts_t2i.jsonl}"
OUT="${OUT:-${ROOT}/outputs/panova_8k}"
CKPT="${PANOVA_CKPT:-${ROOT}/weights/panova}"

test -s "${CKPT}/pytorch_lora_weights.safetensors"
test -s "${ROOT}/weights/detailer/detailer.pt"
test -s "${JOBS}"
mkdir -p "${OUT}"

ARGS=(
  --jobs "${JOBS}"
  --out "${OUT}"
  --panova-checkpoint "${CKPT}"
  --resolution 4k
)
if [[ "${SKIP_DECODE:-0}" == "1" ]]; then
  ARGS+=(--skip-decode)
fi
if [[ "${SKIP_T2I:-0}" == "1" ]]; then
  ARGS+=(--skip-t2i)
fi

exec "${PY}" -u "${ROOT}/infer/panorama_t2i_8k.py" "${ARGS[@]}" "$@"
