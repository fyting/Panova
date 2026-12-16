#!/usr/bin/env python3
"""In-out painting on a condition ERP (cube-face mask or explicit mask image).

JSONL fields per job:
  prompt_id, prompt, seed, image (condition ERP path),
  task: inpaint|outpaint,
  face: front|right|back|left  (used when mask is omitted),
  mask: optional path to a single-channel / RGB mask (white = edit region for inpaint)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infer.common import (  # noqa: E402
    attach_erp_detail,
    exists_nonempty,
    load_flux_pipe,
    load_yaml,
    mu_tokens_for_erp,
    panova_root,
    resolve_erp_size,
    resolve_flux_path,
)
from panova.circular import (  # noqa: E402
    apply_circular_rope,
    crop_circular_prediction,
    encode_circular_latents,
    prepare_circular_transformer_inputs,
)
from panova.detail_runtime import erp_owner  # noqa: E402
from panova.detail_gate import detail_strength  # noqa: E402
from panova.edit import batch_unknown_mask, condition_pixels  # noqa: E402
from panova.opd_targets import default_lora_targets  # noqa: E402
from panova.strip_decode import install_strip_decode  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--resolution",
        type=str,
        default=None,
        choices=("1k", "2k", "4k"),
        help="ERP preset: 1k=1024x512, 2k=2048x1024, 4k=4096x2048 (default from config / 4k)",
    )
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_erp_context(transformer, sigmas, token_height, token_width, text_length, reference_length=0):
    owner = erp_owner(transformer) or transformer
    sigma = sigmas.detach().reshape(-1).float()
    tau = float(getattr(owner, "_erp_tau", 0.08))
    owner._erp_sigma = sigma
    owner._erp_token_height = int(token_height)
    owner._erp_token_width = int(token_width)
    owner._erp_text_length = int(text_length)
    owner._erp_reference_length = int(reference_length)
    owner._erp_gate_detail = detail_strength(sigma, tau)[:, None, None]


def load_rgb(path: Path, width: int, height: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0


def tensor_to_png(pixels: torch.Tensor) -> Image.Image:
    array = pixels.detach().float().clamp(-1, 1)
    array = ((array[0] + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array, mode="RGB")


def bn_stats(pipe, device):
    mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).float()
    std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).float()
    return mean.to(device), std.to(device)


def empirical_mu(source_tokens: int, steps: int) -> float:
    import diffusers.pipelines.flux2.pipeline_flux2_klein as klein

    return float(klein.compute_empirical_mu(int(source_tokens), int(steps)))


def load_edit_pipe(checkpoint: Path, flux_path: str, device: torch.device, lora_rank: int, lora_alpha: float):
    from diffusers import Flux2KleinPipeline
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft.utils import set_peft_model_state_dict

    weights = checkpoint / "pytorch_lora_weights.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    dtype = torch.bfloat16
    pipe = load_flux_pipe(flux_path, dtype)
    pipe.transformer.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.transformer.add_adapter(
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            init_lora_weights=False,
            target_modules=default_lora_targets(),
        )
    )
    # ERP branches attach onto PEFT linears; load LoRA weights after adapter exists.
    attach_erp_detail(pipe, checkpoint)
    state = Flux2KleinPipeline.lora_state_dict(str(checkpoint))
    state = {
        key.replace("transformer.", "", 1): value
        for key, value in state.items()
        if key.startswith("transformer.")
    }
    state = convert_unet_state_dict_to_peft(state)
    incompatible = set_peft_model_state_dict(pipe.transformer, state, adapter_name="default")
    missing = [k for k in (getattr(incompatible, "missing_keys", []) or []) if "lora_" in k]
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    if missing or unexpected:
        raise RuntimeError(f"LoRA load incomplete missing={missing[:8]} unexpected={unexpected[:8]}")
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    install_strip_decode(pipe.vae, verbose=False)
    pipe.vae.use_tiling = False
    pipe.transformer.to(device)
    pipe.text_encoder.to(device)
    pipe.vae.to("cpu")
    mean, std = bn_stats(pipe, device)
    return pipe, mean, std, dtype


@torch.inference_mode()
def encode_text(pipe, prompt: str, device: torch.device, max_length: int, layers: tuple[int, ...]):
    pipe.text_encoder.to(device)
    kwargs = {
        "device": device,
        "max_sequence_length": max_length,
        "text_encoder_out_layers": layers,
    }
    embeds, text_ids = pipe.encode_prompt(prompt=[prompt], **kwargs)
    negative, negative_ids = pipe.encode_prompt(prompt=[""], **kwargs)
    pipe.text_encoder.to("cpu")
    release()
    return embeds, text_ids, negative, negative_ids


@torch.inference_mode()
def encode_condition(pipe, pixels, device, mean, std):
    from diffusers import Flux2KleinPipeline

    pipe.vae.to(device)
    raw = encode_circular_latents(pipe.vae, pixels.to(device=device, dtype=pipe.vae.dtype))
    packed = Flux2KleinPipeline._patchify_latents(raw)
    pipe.vae.to("cpu")
    release()
    mean = mean.to(device=packed.device, dtype=packed.dtype)
    std = std.to(device=packed.device, dtype=packed.dtype)
    return (packed - mean) / std


@torch.inference_mode()
def sample_edit(
    pipe,
    latents,
    reference,
    text_pos,
    text_neg,
    device,
    mean,
    std,
    steps: int,
    guidance: float,
    mu: float,
):
    from diffusers import Flux2KleinPipeline

    embeds, text_ids = text_pos
    negative_embeds, negative_ids = text_neg
    image_ids = Flux2KleinPipeline._prepare_latent_ids(latents).to(device)
    reference_ids = None
    if reference is not None:
        reference_ids = image_ids.clone()
        reference_ids[..., 0] = 10
    _, _, (token_height, token_width) = prepare_circular_transformer_inputs(
        latents, image_ids, padding_tokens=0, position_id_mode="continuous"
    )
    pipe.scheduler.set_timesteps(
        num_inference_steps=steps,
        device=device,
        sigmas=np.linspace(1.0, 1.0 / steps, steps),
        mu=mu,
    )

    def velocity(sample_latent, timestep, cond, ids):
        packed, packed_ids, _ = prepare_circular_transformer_inputs(
            sample_latent, image_ids, padding_tokens=0, position_id_mode="continuous"
        )
        hidden = packed
        token_ids = packed_ids
        reference_length = 0
        if reference is not None:
            ref_packed, ref_ids, _ = prepare_circular_transformer_inputs(
                reference, reference_ids, padding_tokens=0, position_id_mode="continuous"
            )
            hidden = torch.cat([packed, ref_packed], dim=1)
            token_ids = torch.cat([packed_ids, ref_ids], dim=1)
            reference_length = int(ref_packed.shape[1])
        sigma = (timestep / 1000).detach().reshape(-1).float()
        set_erp_context(
            pipe.transformer,
            sigma,
            token_height,
            token_width,
            int(cond.shape[1]),
            reference_length=reference_length,
        )
        with apply_circular_rope(pipe.transformer, token_width, None, 2):
            prediction = pipe.transformer(
                hidden_states=hidden,
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=cond,
                txt_ids=ids,
                img_ids=token_ids,
                return_dict=False,
            )[0]
        prediction = prediction[:, : packed.shape[1]]
        return crop_circular_prediction(prediction, token_height, token_width, 0)

    for index, timestep_value in enumerate(pipe.scheduler.timesteps):
        timestep = timestep_value.expand(latents.shape[0]).to(device=device, dtype=latents.dtype)
        positive = velocity(latents, timestep, embeds, text_ids)
        unconditional = velocity(latents, timestep, negative_embeds, negative_ids)
        pred = unconditional + guidance * (positive - unconditional)
        latents = pipe.scheduler.step(pred, timestep_value, latents, return_dict=False)[0].to(latents.dtype)
        if index % 10 == 0 or index + 1 == steps:
            print(f"  step {index + 1}/{steps}", flush=True)

    mean = mean.to(device=latents.device, dtype=latents.dtype)
    std = std.to(device=latents.device, dtype=latents.dtype)
    raw = Flux2KleinPipeline._unpatchify_latents(latents * std + mean)
    return raw


def build_condition(source: torch.Tensor, task: str, face: str, fill, mask_path: Path | None, height: int, width: int):
    if mask_path is not None:
        with Image.open(mask_path) as mask_img:
            mask_img = mask_img.convert("L").resize((width, height), Image.Resampling.NEAREST)
            mask_np = np.asarray(mask_img, dtype=np.float32) / 255.0
        unknown = torch.from_numpy(mask_np)[None, None]
        if task == "outpaint":
            unknown = 1.0 - unknown
    else:
        unknown = batch_unknown_mask(height, width, task, [face], device="cpu", dtype=torch.float32)
    valid = torch.ones(1, 1, height, width, dtype=torch.float32)
    return condition_pixels(source, valid, unknown, fill)


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    infer_cfg = config.get("infer") or {}
    root = panova_root()
    checkpoint = Path(
        os.environ.get("PANOVA_IN_OUT_CKPT")
        or args.checkpoint
        or infer_cfg.get("checkpoint")
        or (root / "weights" / "in_out_painting")
    )
    width, height = resolve_erp_size(
        resolution=args.resolution,
        width=args.width,
        height=args.height,
        default_width=int(infer_cfg.get("width", 4096)),
        default_height=int(infer_cfg.get("height", 2048)),
    )
    steps = int(args.num_inference_steps or infer_cfg.get("num_inference_steps", 50))
    guidance = float(
        args.guidance_scale if args.guidance_scale is not None else infer_cfg.get("guidance_scale", 4.0)
    )
    fill = list(infer_cfg.get("fill", [128, 128, 128]))
    if "mu_source_tokens" in infer_cfg and args.resolution is None and args.width is None and args.height is None:
        mu_tokens = int(infer_cfg["mu_source_tokens"])
    else:
        mu_tokens = mu_tokens_for_erp(width, height)
    model = config.get("model") or {}
    lora = config.get("lora") or {}
    max_length = int(model.get("max_sequence_length", 256))
    layers = tuple(model.get("text_encoder_out_layers", [9, 18, 27]))
    flux_path = resolve_flux_path(model)

    jobs = []
    for index, line in enumerate(args.jobs.read_text(encoding="utf-8").splitlines()):
        if not line.strip() or index % args.num_shards != args.shard_index:
            continue
        job = json.loads(line)
        task = str(job.get("task", "inpaint"))
        face = str(job.get("face", "front"))
        dest = args.out / job["prompt_id"] / f"{task}_{face}_seed_{int(job['seed'])}.png"
        if exists_nonempty(dest):
            print(f"skip existing {dest}", flush=True)
            continue
        job["dest"] = str(dest)
        job["task"] = task
        job["face"] = face
        jobs.append(job)
    print(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "pending": len(jobs),
                "steps": steps,
                "guidance": guidance,
                "size": [width, height],
                "mu_tokens": mu_tokens,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not jobs:
        return

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe, mean, std, dtype = load_edit_pipe(
        checkpoint,
        flux_path,
        device,
        int(lora.get("rank", 64)),
        float(lora.get("alpha", 64)),
    )
    mu = empirical_mu(mu_tokens, steps)
    noise_shape = (1, mean.shape[1], height // 16, width // 16)

    for done, job in enumerate(jobs, 1):
        print(f"[{done}/{len(jobs)}] {job['prompt_id']} {job['task']} face={job['face']} seed={job['seed']}", flush=True)
        image_path = Path(job["image"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        source = load_rgb(image_path, width, height)
        mask_path = Path(job["mask"]) if job.get("mask") else None
        condition = build_condition(source, job["task"], job["face"], fill, mask_path, height, width)
        cond_path = Path(job["dest"]).with_name(Path(job["dest"]).stem + "_condition.png")
        cond_path.parent.mkdir(parents=True, exist_ok=True)
        tensor_to_png(condition).save(cond_path)

        text = encode_text(pipe, job["prompt"], device, max_length, layers)
        positive, negative = text[:2], text[2:]
        reference = encode_condition(pipe, condition, device, mean, std)
        generator = torch.Generator(device="cpu").manual_seed(int(job["seed"]))
        noise = torch.randn(noise_shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
        raw = sample_edit(pipe, noise, reference, positive, negative, device, mean, std, steps, guidance, mu)

        pipe.vae.to(device)
        with torch.inference_mode():
            # circular decode via strip-aware vae already installed; pad in decode helper
            from infer.common import apply_circular_latent_decode

            with apply_circular_latent_decode(pipe.vae, int((config.get("circular_latent") or {}).get("fraction", 8))):
                decoded = pipe.vae.decode(raw.to(device=device, dtype=pipe.vae.dtype), return_dict=False)[0]
        pipe.vae.to("cpu")
        image = tensor_to_png(decoded.float())
        dest = Path(job["dest"])
        tmp = dest.with_suffix(".png.tmp")
        image.save(tmp, format="PNG")
        tmp.replace(dest)
        print(f"wrote {dest}", flush=True)
        release()

    print("Finished edit jobs", flush=True)


if __name__ == "__main__":
    main()
