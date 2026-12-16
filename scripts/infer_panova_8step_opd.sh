#!/usr/bin/env bash
# Panova-8step-opd T2I (8 steps, CFG 1). Needs weights/panova + weights/panova_8step_opd.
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
OUT="${OUT:-${ROOT}/outputs/panova_8step_opd}"
CFG="${CFG:-${ROOT}/configs/infer_panova_8step_opd.yaml}"
CKPT="${PANOVA_CKPT:-${ROOT}/weights/panova}"
DISTILL="${PANOVA_8STEP_OPD_DISTILL:-${ROOT}/weights/panova_8step_opd/distill_lora.safetensors}"

test -s "${CKPT}/pytorch_lora_weights.safetensors"
test -s "${CKPT}/erp_detail.safetensors"
test -s "${CKPT}/erp_adapter_metadata.json"
test -s "${DISTILL}"
test -s "${JOBS}"

mkdir -p "${OUT}"
exec "${PY}" -u "${ROOT}/infer/panorama_t2i.py" \
  --jobs "${JOBS}" \
  --out "${OUT}" \
  --config "${CFG}" \
  --panova-checkpoint "${CKPT}" \
  --distill-lora "${DISTILL}" \
  "$@"
