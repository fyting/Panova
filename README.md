# Panova 1.0: A Foundation Model for Panoramic Image Generation

[![Weights](https://img.shields.io/badge/Weights-Hugging%20Face-yellow)](https://huggingface.co/buaadwxl/Panova)
[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b)](https://arxiv.org/abs/2612.26631)
[![Project Page](https://img.shields.io/badge/Project-Page-287F62)](https://fyting.github.io/Panova-1.0/)

<p align="center">
  <a href="https://fyting.github.io/Panova-1.0/">
    <img src="assets/panova-launch-teaser.webp" width="100%" alt="Panova 1.0 launch preview — explore 360° panoramas on the project page">
  </a>
</p>

**Panova 1.0 is a foundation model for 360° panoramic image generation.** Its data pipeline curates one million high-quality, captioned ERP panoramas from 12.2 million candidates. Built on FLUX.2-klein-base-9B, Panova combines ERP-aware geometric adaptation, Sphere-aware Detail LoRA, and step- and region-aware on-policy distillation (SR-OPD), and is evaluated on Panobench. The Panova framework further supports 8-step panoramic generation, panorama inpainting and outpainting, and high-resolution detail enhancement.

This repository releases inference and the Panobench prompt sets. Training code and the full Panobench evaluation pipeline are not included yet.

## 🌟 Features

- **ERP-aware geometric adaptation.** Circular positional encoding, circular latent encoding and decoding, and projection-aware flow matching on FLUX.2-klein-base-9B.
- **Sphere-aware Detail LoRA and SR-OPD.** Detail transfer that keeps the panorama consistent on the sphere. SR-OPD also provides 8-step sampling.
- **Panorama inpainting and outpainting.** Cube-face edits on a condition ERP.
- **High-resolution detail enhancement.** A one-step residual Detailer (Steppe-Flux.2) that predicts the high-resolution residual missing from an upsampled latent.

![Panova 1.0 overview and applications in spatial intelligence](assets/teaser.png)

## ⏩ Updates

- [x] Pretrained weights for 4K, 2K, and 1K on [Hugging Face](https://huggingface.co/buaadwxl/Panova).
- [ ] Native 8K weights.
- [x] Text-to-panorama inference.
- [x] 8-step panoramic generation.
- [x] Panorama inpainting and outpainting.
- [x] High-resolution detail enhancement.
- [x] Panobench prompt sets.
- [ ] Panobench evaluation pipeline.
- [ ] Training code.

## 🔨 Installation

Clone the repo and create a Python 3.10 environment:

```bash
conda create -n panova python=3.10 -y
conda activate panova
```

Install PyTorch for your CUDA first. The commands below match a CUDA 11.8 driver; pick the wheel that matches yours.

```bash
pip install --upgrade pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install "git+https://github.com/huggingface/diffusers.git"
pip install -r requirements.txt
python -c "from diffusers import Flux2KleinPipeline; print('Flux2KleinPipeline OK')"
```

`Flux2KleinPipeline` has to import before you continue. A PyPI `diffusers` build that does not ship it is too old.

### Base model

[black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B). Accept the license, then either download it into the repo or point at a local copy:

```bash
huggingface-cli login
huggingface-cli download black-forest-labs/FLUX.2-klein-base-9B \
  --local-dir weights/flux2_klein_9b
# or: export PANOVA_FLUX_PATH=/path/to/FLUX.2-klein-base-9B
```

### Panova weights

[buaadwxl/Panova](https://huggingface.co/buaadwxl/Panova). See [`weights/README.md`](weights/README.md) for the file list.

```bash
huggingface-cli download buaadwxl/Panova --local-dir weights \
  --include "config.json" "panova/*" "panova_8step_opd/*" "in_out_painting/*" "detailer/*"
```

If `huggingface.co` is unreachable, prefix the command with `HF_ENDPOINT=https://hf-mirror.com`.

| Directory | Contents |
|-----------|----------|
| `weights/panova/` | 50-step text-to-panorama LoRA and ERP detail adapter |
| `weights/panova_8step_opd/` | 8-step distill LoRA (also needs `weights/panova/`) |
| `weights/in_out_painting/` | Inpainting / outpainting LoRA and ERP detail adapter |
| `weights/detailer/` | High-resolution detail enhancement, `detailer.pt` |

## 📒 Inference

**We recommend 4K (4096 × 2048)** for text-to-panorama generation. Both the 50-step and 8-step models default to 4K. If GPU memory is limited, use **2K (2048 × 1024)**.

| Preset | Panorama size | Use |
|--------|---------------|-----|
| `4k` | 4096 × 2048 | Recommended default · about 47 GB peak allocated VRAM for 50-step generation |
| `2k` | 2048 × 1024 | Lower VRAM usage |
| `1k` | 1024 × 512 | Quick previews |

### 4K inference (recommended)

For comparisons with the [main Panobench results](https://arxiv.org/html/2612.26631v1#S7.SS1), use the first command (4K, 50 Euler steps, CFG 4.0).

```bash
# 50-step text-to-panorama
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova.sh \
  --jobs examples/prompts_t2i.jsonl --out outputs/panova --resolution 4k

# 8-step text-to-panorama
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova_8step_opd.sh \
  --jobs examples/prompts_t2i.jsonl --out outputs/panova_8step_opd --resolution 4k
```

### 2K inference (lower VRAM)

Use the same weights with `--resolution 2k`. The commands below save results separately from the 4K outputs.

```bash
# 50-step text-to-panorama
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova.sh \
  --jobs examples/prompts_t2i.jsonl --out outputs/panova_2k --resolution 2k

# 8-step text-to-panorama
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova_8step_opd.sh \
  --jobs examples/prompts_t2i.jsonl --out outputs/panova_8step_opd_2k --resolution 2k
```

### Input format and options

Each line of the JSONL is one job:

```json
{"prompt_id": "demo_mountain", "seed": 42, "prompt": "A panoramic alpine meadow at sunset..."}
```

`--width` and `--height` set a custom 2:1 ERP. Do not combine them with `--resolution`. Other forwarded flags include `--num-inference-steps` and `--guidance-scale`.

| Model | Script | Default | Weights |
|-------|--------|---------|---------|
| Panova | `scripts/infer_panova.sh` | 50 steps, CFG 4 | `weights/panova/` |
| Panova 8-step | `scripts/infer_panova_8step_opd.sh` | 8 steps, CFG 1 | `weights/panova/` + `weights/panova_8step_opd/` |

### Writing panorama prompts

Start with the **visual style and main scene**, then describe what you would see as you turn around. Follow a continuous feature through the scene, such as a lawn connecting several dining decks. Add concrete details about light and texture, such as parasols casting sharp shadows across the grass.

See the [prompt guide](examples/README.md) or try the [prompts and seeds](examples/prompt_guide.jsonl) with any of the commands above using `--jobs examples/prompt_guide.jsonl`.

## 🎨 Inpainting & Outpainting

Editing also defaults to **4K**. For lower VRAM usage, replace `--resolution 4k` with `--resolution 2k` in either command below.

Editing uses a cube-face mask on the condition ERP. `face` is one of `front`, `right`, `back`, `left`. An optional `mask` image overrides that face; for inpainting, white is the region to regenerate.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_in_out_painting.sh \
  --jobs examples/edit_inpaint_front.jsonl --out outputs/inpaint --resolution 4k

CUDA_VISIBLE_DEVICES=0 bash scripts/infer_in_out_painting.sh \
  --jobs examples/edit_outpaint_front.jsonl --out outputs/outpaint --resolution 4k
```

```json
{
  "prompt_id": "demo_inpaint_front",
  "seed": 42,
  "task": "inpaint",
  "face": "front",
  "image": "examples/sample_erp_4k.png",
  "prompt": "A panoramic alpine meadow..."
}
```

`task` is `inpaint` or `outpaint`. The script also writes `*_condition.png`: gray marks the region to generate. The finished ERP is `…_seed_N.png`.

## 🔎 High-resolution Detail Enhancement

The Detailer takes a raw VAE 4K latent (`[1, 32, 256, 512]`), applies circular padding, predicts the high-resolution residual in one step, and crops back to `[1, 32, 512, 1024]`. An optional 3-strip bf16 decode writes the ERP. This is residual detail enhancement, not native 8k generation. Do not keep the diffusion transformer and the high-resolution decode on the GPU at the same time.

| Phase | Peak allocated | Peak reserved |
|-------|----------------|---------------|
| Panova 4k text-to-panorama | 46.82 GB | 49.85 GB |
| Detailer only | 11.73 GB | 12.29 GB |
| 8192 strip decode | 118.25 GB | 127.80 GB |

```bash
# 4k latent → 8192 latent only (~12GB)
LATENT=/path/to/x_4k.npy SKIP_DECODE=1 bash scripts/infer_8k_detailer.sh

# 4k latent → 8192 latent + PNG (decode needs ~118–128GB)
LATENT=/path/to/x_4k.npy bash scripts/infer_8k_detailer.sh

# 8192 latent → PNG
LATENT=/path/to/x_8k.npy bash scripts/decode_8k_latent.sh

# 50-step Panova, then the Detailer
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_panova_8k.sh
```

Weights live at `weights/detailer/detailer.pt`.

## 📊 Panobench prompts

The six prompt sets used by Panobench are in [`panobench/prompts/`](panobench/prompts). Each line is one prompt, `{"caption": "..."}`. There are 2,261 prompts in total. The same prompt uses the same random seeds for every model: 42, 123, 2024, and 3407 when four images are generated. Target-style evaluation, real-world distribution comparison, and fine-grained QA use seed 42.

| Prompt set | File | Prompts | Images per prompt |
|------------|------|---------|-------------------|
| General Scene | `general_scene.jsonl` | 473 | 4 |
| Style | `style.jsonl` | 311 | 4 |
| Dedicated Quality and Aesthetics | `dedicated_quality_aesthetics.jsonl` | 100 | 4 |
| Short | `short.jsonl` | 100 | 4 |
| Real-world Reference | `real_world_reference.jsonl` | 1,092 | 1 |
| Fine-grained QA | `fine_grained_qa.jsonl` | 185 | 1 |

General Scene covers indoor, natural outdoor, man-made outdoor, and semi-open scenes. Style specifies photographic, rendering, and artistic styles. Dedicated Quality and Aesthetics is rewritten toward natural documentary photography. Short keeps the scene and drops most object-attribute and layout constraints. Each Real-world Reference prompt matches one Matterport3D test panorama. Fine-grained QA contains the 185 generation prompts; the questions and the rest of the evaluation pipeline are not in this release.

## 🤝 Acknowledgement

* [diffusers](https://github.com/huggingface/diffusers)
* [FLUX.2 Klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
* Steppe-Flux.2, for the Detailer architecture

## 📖 Citation

```bibtex
@misc{wang2026panova10foundationmodel,
  title         = {Panova 1.0: A Foundation Model for Panoramic Image Generation},
  author        = {Xinliang Wang and Yifeng Shi and Mingwei Xing and
                   Weiwei Tan and Zhenjia Li and Jinrang Jia},
  year          = {2026},
  eprint        = {2612.26631},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.26631}
}
```

Stars are welcome ⭐
