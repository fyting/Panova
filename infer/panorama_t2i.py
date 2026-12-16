#!/usr/bin/env python3
"""Panova / Panova-8step-opd text-to-panorama (T2I) inference."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infer.common import (  # noqa: E402
    attach_erp_detail,
    exists_nonempty,
    inference_circular,
    load_adapter,
    load_distill_lora,
    load_flux_pipe,
    load_yaml,
    panova_root,
    resolve_erp_size,
    resolve_flux_path,
    wrap_erp_forward,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True, help="JSONL with prompt_id/prompt/seed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--panova-checkpoint",
        type=Path,
        default=None,
        help="Dir with pytorch_lora_weights.safetensors + erp_detail + metadata",
    )
    parser.add_argument(
        "--distill-lora",
        type=Path,
        default=None,
        help="distill_lora.safetensors for Panova-8step-opd",
    )
    parser.add_argument("--skip-distill", action="store_true")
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
    parser.add_argument(
        "--save-4k-latent",
        action="store_true",
        help="also save raw VAE 4k latent .npy next to PNG (for the Detailer)",
    )
    parser.add_argument(
        "--latent-only",
        action="store_true",
        help="skip PNG; require --save-4k-latent (saves latent via latent_save_path)",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    infer_cfg = config.get("infer") or {}
    root = panova_root()

    panova_ckpt = Path(
        os.environ.get("PANOVA_CKPT")
        or args.panova_checkpoint
        or infer_cfg.get("panova_checkpoint")
        or (root / "weights" / "panova")
    )
    distill_path = Path(
        os.environ.get("PANOVA_8STEP_OPD_DISTILL")
        or args.distill_lora
        or infer_cfg.get("distill_lora")
        or (root / "weights" / "panova_8step_opd" / "distill_lora.safetensors")
    )
    skip_distill = bool(args.skip_distill or infer_cfg.get("skip_distill", False))

    width, height = resolve_erp_size(
        resolution=args.resolution,
        width=args.width,
        height=args.height,
        default_width=int(infer_cfg.get("width", 4096)),
        default_height=int(infer_cfg.get("height", 2048)),
    )
    steps = int(args.num_inference_steps or infer_cfg.get("num_inference_steps", 50))
    guidance = float(args.guidance_scale if args.guidance_scale is not None else infer_cfg.get("guidance_scale", 4.0))

    lora_weights = panova_ckpt / "pytorch_lora_weights.safetensors"
    if not lora_weights.is_file():
        raise FileNotFoundError(lora_weights)

    if args.latent_only and not args.save_4k_latent:
        raise SystemExit("--latent-only requires --save-4k-latent")

    jobs = []
    for index, line in enumerate(args.jobs.read_text(encoding="utf-8").splitlines()):
        if not line.strip() or index % args.num_shards != args.shard_index:
            continue
        job = json.loads(line)
        dest = args.out / job["prompt_id"] / f"seed_{int(job['seed'])}.png"
        latent_dest = args.out / job["prompt_id"] / f"seed_{int(job['seed'])}_4k.npy"
        if args.latent_only:
            if exists_nonempty(latent_dest):
                print(f"skip existing {latent_dest}", flush=True)
                continue
        elif exists_nonempty(dest) and (
            (not args.save_4k_latent) or exists_nonempty(latent_dest)
        ):
            print(f"skip existing {dest}", flush=True)
            continue
        job["dest"] = dest
        job["latent_dest"] = latent_dest if args.save_4k_latent else None
        jobs.append(job)

    print(
        json.dumps(
            {
                "panova_checkpoint": str(panova_ckpt),
                "distill": None if skip_distill else str(distill_path),
                "pending": len(jobs),
                "steps": steps,
                "guidance": guidance,
                "size": [width, height],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not jobs:
        return

    import torch
    from panova.strip_decode import install_strip_decode

    model = config.get("model") or {}
    flux_path = resolve_flux_path(model)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = load_flux_pipe(flux_path, torch.bfloat16)

    lora = config.get("lora") or {}
    report = load_adapter(
        pipe,
        lora_weights,
        int(lora.get("rank", 64)),
        float(lora.get("alpha", 64)),
        "default",
    )
    report["erp"] = attach_erp_detail(pipe, panova_ckpt)
    if not skip_distill:
        distill_cfg = config.get("distill_lora") or {}
        if not distill_path.is_file():
            raise FileNotFoundError(distill_path)
        report["distill"] = load_distill_lora(
            pipe,
            distill_path,
            int(distill_cfg.get("rank", 32)),
            float(distill_cfg.get("alpha", 32)),
        )
    print("loaded " + json.dumps(report, sort_keys=True), flush=True)

    for component in (pipe.transformer, pipe.text_encoder, pipe.vae):
        component.eval()
        component.requires_grad_(False)
    install_strip_decode(pipe.vae, verbose=False)
    pipe.vae.use_tiling = False
    pipe.to("cuda:0")

    crope = config.get("crope") or {"enabled": True, "k": None, "width_axis": 2}
    latent = config.get("circular_latent") or {"enabled": True}
    max_length = int(model.get("max_sequence_length", 256))
    layers = tuple(model.get("text_encoder_out_layers", [9, 18, 27]))

    def generate(prompt: str, seed: int, *, latent_save_path: Path | None, latent_only: bool):
        kwargs = dict(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            max_sequence_length=max_length,
            text_encoder_out_layers=layers,
        )
        if latent_save_path is not None:
            latent_save_path.parent.mkdir(parents=True, exist_ok=True)
            kwargs["latent_save_path"] = str(latent_save_path)
        if latent_only:
            kwargs["output_type"] = "latent"
            return pipe(**kwargs).images[0]
        return pipe(**kwargs).images[0]

    written = 0
    started = time.perf_counter()
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(inference_circular(pipe, crope, bool(latent.get("enabled"))))
        circular_forward = pipe.transformer.forward
        if getattr(pipe, "_erp_struct_detail", None):
            pipe.transformer.forward = wrap_erp_forward(pipe, circular_forward)
        try:
            for done, job in enumerate(jobs, 1):
                dest = Path(job["dest"])
                latent_dest = job.get("latent_dest")
                print(f"[{done}/{len(jobs)}] {job['prompt_id']} seed={job['seed']}", flush=True)
                out = generate(
                    job["prompt"],
                    int(job["seed"]),
                    latent_save_path=Path(latent_dest) if latent_dest else None,
                    latent_only=bool(args.latent_only),
                )
                if not args.latent_only:
                    image = out.convert("RGB")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(".png.tmp")
                    image.save(tmp, format="PNG")
                    tmp.replace(dest)
                    print(f"wrote {dest}", flush=True)
                if latent_dest:
                    print(f"wrote latent {latent_dest}", flush=True)
                written += 1
        finally:
            if getattr(pipe, "_erp_struct_detail", None):
                pipe.transformer.forward = circular_forward
    print(
        f"Finished shard {args.shard_index}: {written} images in {time.perf_counter() - started:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
