#!/usr/bin/env bash
# Panova T2I (50 steps, CFG 4). Requires weights/panova/.
# Resolution: pass --resolution {1k,2k,4k} (default 4k from config).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -z "${PANOVA_FLUX_PATH:-}" && -e "${ROOT}/weights/flux2_klein_9b" ]]; then
  export PANOVA_FLUX_PATH="${ROOT}/weights/flux2_klein_9b"
fi
PY="${PY:-python3}"
JOBS="${JOBS:-${ROOT}/examples/prompts_t2i.jsonl}"
OUT="${OUT:-${ROOT}/outputs/panova}"
CFG="${CFG:-${ROOT}/configs/infer_panova.yaml}"
CKPT="${PANOVA_CKPT:-${ROOT}/weights/panova}"

test -s "${CKPT}/pytorch_lora_weights.safetensors"
test -s "${CKPT}/erp_detail.safetensors"
test -s "${CKPT}/erp_adapter_metadata.json"
test -s "${JOBS}"

mkdir -p "${OUT}"
exec "${PY}" -u "${ROOT}/infer/panorama_t2i.py" \
  --jobs "${JOBS}" \
  --out "${OUT}" \
  --config "${CFG}" \
  --panova-checkpoint "${CKPT}" \
  --skip-distill \
  "$@"
