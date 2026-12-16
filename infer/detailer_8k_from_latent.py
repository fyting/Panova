#!/usr/bin/env python3
"""4K raw VAE latent → Detailer (pad / one-step residual / crop) → optional 3strip PNG.

Peak VRAM (measured): Detailer ~12GB; 8192 strip decode ~118–128GB (H200).

Prefer ``scripts/infer_8k_detailer.sh`` so decode runs in a fresh process after the Detailer.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from infer.common import load_yaml, panova_root, resolve_flux_path  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latent", type=Path, default=None, help="single 4k .npy")
    p.add_argument("--latent-dir", type=Path, default=None, help="dir of *.npy")
    p.add_argument("--out", type=Path, required=True, help="output dir")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--vae-model", type=Path, default=None)
    p.add_argument("--hff", type=float, default=None)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--latent-pad", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--skip-decode", action="store_true", help="only write 8k .npy")
    p.add_argument("--decode-dtype", choices=("bf16", "fp32"), default=None)
    p.add_argument("--strip-height", type=int, default=None)
    p.add_argument("--strip-overlap", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def free_cuda(*items) -> None:
    import torch

    for item in items:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def collect_inputs(args) -> list[Path]:
    if args.latent is not None:
        return [args.latent]
    if args.latent_dir is None:
        raise SystemExit("pass --latent or --latent-dir")
    files = sorted(args.latent_dir.glob("*.npy"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no .npy under {args.latent_dir}")
    return files


def tensor_to_pil(recon):
    import numpy as np
    from PIL import Image

    x = recon.detach().float().cpu().clamp(-1, 1)
    arr = ((x[0].permute(1, 2, 0).numpy() + 1.0) * 127.5).round().astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    args = parse_args()
    root = panova_root()
    cfg_path = args.config or (root / "configs" / "infer_8k_detailer.yaml")
    config = load_yaml(cfg_path) if cfg_path.is_file() else {}
    dcfg = config.get("detailer") or {}
    decode_cfg = config.get("decode") or {}

    def resolve_path(value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        return path

    ckpt = resolve_path(
        args.checkpoint
        or os.environ.get("PANOVA_DETAILER")
        or os.environ.get("PANOVA_8K_DETAILER")
        or dcfg.get("checkpoint")
        or (root / "weights" / "detailer" / "detailer.pt")
    )
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    vae_model = Path(
        args.vae_model
        or os.environ.get("PANOVA_FLUX_PATH")
        or resolve_flux_path(config.get("model"))
    )
    if not Path(vae_model).is_absolute() and not str(vae_model).startswith("black-forest"):
        vae_model = resolve_path(vae_model)
    hff = float(args.hff if args.hff is not None else dcfg.get("hff", 0.7))
    guidance = float(
        args.guidance if args.guidance is not None else dcfg.get("guidance", 1.0)
    )
    pad = int(args.latent_pad if args.latent_pad is not None else dcfg.get("latent_pad", 16))
    seed = int(args.seed if args.seed is not None else dcfg.get("seed", 0))
    strip_h = int(
        args.strip_height
        if args.strip_height is not None
        else decode_cfg.get("strip_height", 256)
    )
    strip_o = int(
        args.strip_overlap
        if args.strip_overlap is not None
        else decode_cfg.get("strip_overlap", 128)
    )
    dtype_name = args.decode_dtype or decode_cfg.get("dtype", "bf16")

    files = collect_inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    latent_out = args.out / "latents8k"
    png_out = args.out / "png_8k"
    latent_out.mkdir(parents=True, exist_ok=True)
    if not args.skip_decode:
        png_out.mkdir(parents=True, exist_ok=True)

    import torch
    from diffusers import AutoencoderKLFlux2

    from panova.detailer_8k.bridge import bn_stats
    from panova.detailer_8k.load import load_student
    from panova.detailer_8k.protocol import upscale_4k_latent_to_8k
    from panova.strip_decode import decode_circular_strips

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(
        json.dumps(
            {
                "checkpoint": str(ckpt),
                "vae": str(vae_model),
                "n": len(files),
                "hff": hff,
                "guidance": guidance,
                "latent_pad": pad,
                "skip_decode": bool(args.skip_decode),
                "strip": [strip_h, strip_o],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    vae_bn = AutoencoderKLFlux2.from_pretrained(
        str(vae_model),
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    vae_bn.eval().requires_grad_(False)
    bn_mean, bn_std = bn_stats(vae_bn, torch.device("cpu"), torch.float32)
    del vae_bn
    free_cuda()

    student = load_student(ckpt, str(dcfg.get("weights", "ema")), device)
    import numpy as np

    written_lat = 0
    for done, path in enumerate(files, 1):
        t0 = time.perf_counter()
        arr = np.load(path)
        lat4 = torch.from_numpy(arr).float()
        print(f"[{done}/{len(files)}] detailer {path.name} shape={tuple(lat4.shape)}", flush=True)
        lat8 = upscale_4k_latent_to_8k(
            student,
            lat4,
            bn_mean=bn_mean,
            bn_std=bn_std,
            hff=hff,
            guidance=guidance,
            latent_pad=pad,
            seed=seed,
            device=device,
        )
        dest_npy = latent_out / f"{path.stem}.npy"
        np.save(dest_npy, lat8.numpy())
        written_lat += 1
        print(f"wrote {dest_npy} in {time.perf_counter() - t0:.1f}s", flush=True)
        free_cuda(lat4, lat8)

    del student
    free_cuda()
    print(f"detailer done n={written_lat}", flush=True)
    if args.skip_decode:
        return

    decode_dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
    vae = AutoencoderKLFlux2.from_pretrained(
        str(vae_model),
        subfolder="vae",
        torch_dtype=decode_dtype,
        local_files_only=True,
    )
    vae.to(device).eval().requires_grad_(False)
    vae.use_tiling = False

    for done, path in enumerate(files, 1):
        npy8 = latent_out / f"{path.stem}.npy"
        dest = png_out / f"{path.stem}.png"
        t0 = time.perf_counter()
        arr = np.load(npy8)
        z = torch.from_numpy(arr).to(device=device, dtype=decode_dtype)
        if z.ndim == 3:
            z = z.unsqueeze(0)
        print(f"[{done}/{len(files)}] decode {npy8.name}", flush=True)
        with torch.inference_mode():
            recon = decode_circular_strips(
                vae, z, strip_height=strip_h, overlap_rows=strip_o
            )
        image = tensor_to_pil(recon)
        tmp = dest.with_suffix(".png.tmp")
        image.save(tmp, format="PNG")
        tmp.replace(dest)
        print(f"wrote {dest} in {time.perf_counter() - t0:.1f}s size={image.size}", flush=True)
        free_cuda(z, recon, image)

    print("decode done", flush=True)


if __name__ == "__main__":
    main()
