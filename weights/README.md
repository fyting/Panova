# Weights

Place adapter weights in these directories (or symlink them). The weights on Hugging Face support 1k, 2k, and 4k. Native 8k weights are coming soon. **Do not** ship FLUX.2 Klein base weights here — use [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).

| Directory | Contents |
|-----------|----------|
| `panova/` | `pytorch_lora_weights.safetensors`, `erp_detail.safetensors`, `erp_adapter_metadata.json` |
| `panova_8step_opd/` | `distill_lora.safetensors` (also needs `panova/` at runtime) |
| `in_out_painting/` | same three files as `panova/` |
| `detailer/` | `detailer.pt` (one-step Detailer; keys: `model`/`ema`/`model_config`/`architecture`). Residual detail enhancement, not a native 8k generator. |

Published as [buaadwxl/Panova](https://huggingface.co/buaadwxl/Panova):

```bash
huggingface-cli download buaadwxl/Panova --local-dir weights \
  --include "config.json" "panova/*" "panova_8step_opd/*" "in_out_painting/*" "detailer/*"
# mirror: HF_ENDPOINT=https://hf-mirror.com huggingface-cli download ...
```

Expected layout after download:

```text
weights/
  config.json
  panova/
    pytorch_lora_weights.safetensors
    erp_detail.safetensors
    erp_adapter_metadata.json
  panova_8step_opd/
    distill_lora.safetensors
  in_out_painting/
    pytorch_lora_weights.safetensors
    erp_detail.safetensors
    erp_adapter_metadata.json
  detailer/
    detailer.pt
```

## Base FLUX.2 Klein 9B

Model: [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)

```bash
huggingface-cli download black-forest-labs/FLUX.2-klein-base-9B \
  --local-dir weights/flux2_klein_9b
# or: export PANOVA_FLUX_PATH=/path/to/FLUX.2-klein-base-9B
```

If neither is set, configs use the Hugging Face id above and download on first run.
