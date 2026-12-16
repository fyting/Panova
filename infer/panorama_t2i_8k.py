#!/usr/bin/env python3
"""Panova 50-step 4k → Detailer demo (serial unload for VRAM).

Phases (do not co-reside DiT + 8k VAE decode):
  1) Panova T2I → raw 4k latent (~47GB peak on A100-80)
  2) Detailer pad / one-step residual / crop → 8192 latent (~12GB)
  3) 3strip 256/128 bf16 decode → 8192x4096 PNG (~118–128GB; H200)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panova-config", type=Path, default=ROOT / "configs" / "infer_panova.yaml")
    p.add_argument("--detailer-config", type=Path, default=ROOT / "configs" / "infer_8k_detailer.yaml")
    p.add_argument("--panova-checkpoint", type=Path, default=None)
    p.add_argument("--resolution", default="4k", choices=("1k", "2k", "4k"))
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--skip-t2i", action="store_true", help="reuse existing *_4k.npy under --out")
    p.add_argument("--skip-decode", action="store_true", help="stop after 8k latents")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("PY", sys.executable)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    t2i_out = args.out / "stage_4k"
    detailer_out = args.out / "stage_8k"

    if not args.skip_t2i:
        cmd = [
            py,
            "-u",
            str(ROOT / "infer" / "panorama_t2i.py"),
            "--jobs",
            str(args.jobs),
            "--out",
            str(t2i_out),
            "--config",
            str(args.panova_config),
            "--skip-distill",
            "--resolution",
            args.resolution,
            "--save-4k-latent",
            "--latent-only",
        ]
        if args.panova_checkpoint:
            cmd += ["--panova-checkpoint", str(args.panova_checkpoint)]
        if args.num_inference_steps is not None:
            cmd += ["--num-inference-steps", str(args.num_inference_steps)]
        print(json.dumps({"phase": "t2i_4k_latent", "cmd": cmd}, ensure_ascii=False), flush=True)
        subprocess.check_call(cmd, cwd=str(ROOT), env=env)

    # Flatten latents for detailer
    latent_dir = detailer_out / "latents4k"
    latent_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for npy in sorted(t2i_out.glob("*/*_4k.npy")):
        # demo_mountain/seed_42_4k.npy → demo_mountain_seed42_4k.npy
        prompt_id = npy.parent.name
        stem = npy.name.replace("_4k.npy", "").replace("seed_", "seed")
        dest = latent_dir / f"{prompt_id}_{stem}.npy"
        if not dest.exists():
            dest.write_bytes(npy.read_bytes())
        n += 1
    if n == 0:
        raise SystemExit(f"no *_4k.npy under {t2i_out}; run without --skip-t2i")

    # Detailer in its own process; always --skip-decode so CUDA allocator dies with the process.
    cmd = [
        py,
        "-u",
        str(ROOT / "infer" / "detailer_8k_from_latent.py"),
        "--latent-dir",
        str(latent_dir),
        "--out",
        str(detailer_out),
        "--config",
        str(args.detailer_config),
        "--device",
        args.device,
        "--skip-decode",
    ]
    print(json.dumps({"phase": "detailer", "n_latents": n, "cmd": cmd}, ensure_ascii=False), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)

    if not args.skip_decode:
        # Fresh process for 3strip decode (needs ~118–128GB; must not share the Detailer CUDA context).
        env_dec = env.copy()
        env_dec.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        png_out = detailer_out / "png_8k"
        cmd_dec = [
            py,
            "-u",
            str(ROOT / "infer" / "decode_8k_latent.py"),
            "--latent-dir",
            str(detailer_out / "latents8k"),
            "--out",
            str(png_out),
            "--config",
            str(args.detailer_config),
            "--device",
            args.device,
        ]
        print(json.dumps({"phase": "decode_8k", "cmd": cmd_dec}, ensure_ascii=False), flush=True)
        subprocess.check_call(cmd_dec, cwd=str(ROOT), env=env_dec)

    print(json.dumps({"phase": "done", "out": str(args.out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
