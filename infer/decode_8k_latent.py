#!/usr/bin/env python3
"""Decode existing 8k raw VAE latents → 8192×4096 PNG (3strip 256/128 bf16).

Peak VRAM (measured): ~118 GB alloc / ~128 GB reserved — use H200.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

# Before any CUDA init (import torch / first cuda call).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from infer.common import load_yaml, panova_root, resolve_flux_path  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latent", type=Path, default=None, help="single 8k .npy")
    p.add_argument("--latent-dir", type=Path, default=None, help="dir of 8k *.npy")
    p.add_argument("--out", type=Path, required=True, help="PNG output dir")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--vae-model", type=Path, default=None)
    p.add_argument("--decode-dtype", choices=("bf16", "fp32"), default=None)
    p.add_argument("--strip-height", type=int, default=None)
    p.add_argument("--strip-overlap", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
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
    decode_cfg = config.get("decode") or {}

    def resolve_path(value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        return path

    vae_model = Path(
        args.vae_model
        or os.environ.get("PANOVA_FLUX_PATH")
        or resolve_flux_path(config.get("model"))
    )
    if not Path(vae_model).is_absolute() and not str(vae_model).startswith("black-forest"):
        vae_model = resolve_path(vae_model)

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

    import numpy as np
    import torch
    from diffusers import AutoencoderKLFlux2

    from panova.strip_decode import decode_circular_strips

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    decode_dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16


    print(
        json.dumps(
            {
                "vae": str(vae_model),
                "n": len(files),
                "strip": [strip_h, strip_o],
                "dtype": dtype_name,
                "out": str(args.out),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    vae = AutoencoderKLFlux2.from_pretrained(
        str(vae_model),
        subfolder="vae",
        torch_dtype=decode_dtype,
        local_files_only=True,
    )
    vae.to(device).eval().requires_grad_(False)
    vae.use_tiling = False

    for done, path in enumerate(files, 1):
        dest = args.out / f"{path.stem}.png"
        if args.skip_existing and dest.is_file() and dest.stat().st_size > 1000:
            print(f"skip existing {dest}", flush=True)
            continue
        t0 = time.perf_counter()
        arr = np.load(path)
        z = torch.from_numpy(arr).to(device=device, dtype=decode_dtype)
        if z.ndim == 3:
            z = z.unsqueeze(0)
        if tuple(z.shape[-2:]) != (512, 1024):
            raise ValueError(f"{path}: expected latent HxW 512x1024, got {tuple(z.shape)}")
        print(f"[{done}/{len(files)}] decode {path.name} shape={tuple(z.shape)}", flush=True)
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
