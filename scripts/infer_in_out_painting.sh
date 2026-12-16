#!/usr/bin/env bash
# In-out painting. Requires weights/in_out_painting/.
# Resolution: pass --resolution {1k,2k,4k} (default 4k from config).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -z "${PANOVA_FLUX_PATH:-}" && -e "${ROOT}/weights/flux2_klein_9b" ]]; then
  export PANOVA_FLUX_PATH="${ROOT}/weights/flux2_klein_9b"
fi
PY="${PY:-python3}"
JOBS="${JOBS:-${ROOT}/examples/edit_inpaint_front.jsonl}"
OUT="${OUT:-${ROOT}/outputs/inpaint}"
CFG="${CFG:-${ROOT}/configs/infer_in_out_painting.yaml}"
CKPT="${PANOVA_IN_OUT_CKPT:-${ROOT}/weights/in_out_painting}"

test -s "${CKPT}/pytorch_lora_weights.safetensors"
test -s "${CKPT}/erp_detail.safetensors"
test -s "${CKPT}/erp_adapter_metadata.json"
test -s "${JOBS}"

mkdir -p "${OUT}"
exec "${PY}" -u "${ROOT}/infer/edit_panorama.py" \
  --jobs "${JOBS}" \
  --out "${OUT}" \
  --config "${CFG}" \
  --checkpoint "${CKPT}" \
  "$@"
