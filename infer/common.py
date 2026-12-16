"""Shared loading helpers for Panova T2I / in-out painting inference."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FLUX = "black-forest-labs/FLUX.2-klein-base-9B"

# ERP presets (always 2:1). Names match common shorthand: 1k / 2k / 4k.
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "1k": (1024, 512),
    "2k": (2048, 1024),
    "4k": (4096, 2048),
}


def panova_root() -> Path:
    return ROOT


def normalize_resolution(name: str) -> str:
    key = str(name).strip().lower()
    if key.endswith("k") and key[:-1].isdigit():
        key = f"{int(key[:-1])}k"
    if key not in RESOLUTION_PRESETS:
        allowed = ", ".join(RESOLUTION_PRESETS)
        raise ValueError(f"Unknown resolution {name!r}; expected one of: {allowed}")
    return key


def resolve_erp_size(
    resolution: str | None = None,
    width: int | None = None,
    height: int | None = None,
    default_width: int = 4096,
    default_height: int = 2048,
) -> tuple[int, int]:
    """Pick ERP canvas size from ``--resolution`` or ``--width/--height``."""
    if resolution is not None:
        if width is not None or height is not None:
            raise ValueError("Use either --resolution or --width/--height, not both")
        return RESOLUTION_PRESETS[normalize_resolution(resolution)]
    out_w = int(default_width if width is None else width)
    out_h = int(default_height if height is None else height)
    if out_w <= 0 or out_h <= 0 or out_w % 16 or out_h % 16:
        raise ValueError(f"width/height must be positive and divisible by 16, got {out_w}x{out_h}")
    if out_w != 2 * out_h:
        raise ValueError(f"ERP canvas must be 2:1, got {out_w}x{out_h}")
    return out_w, out_h


def mu_tokens_for_erp(width: int, height: int) -> int:
    """Packed latent token count for FLUX.2 Klein ERP (VAE /16, then 2×2 pack)."""
    return (int(width) * int(height)) // 1024


def resolve_flux_path(config_model: dict[str, Any] | None = None) -> str:
    env = os.environ.get("PANOVA_FLUX_PATH", "").strip()
    if env:
        return env
    if config_model:
        path = config_model.get("pretrained_model_name_or_path")
        if path:
            return str(path)
    return DEFAULT_FLUX


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def exists_nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size >= 1


def load_adapter(pipe, weights: Path, rank: int, alpha: float, adapter_name: str) -> dict:
    from peft.tuners.lora.layer import LoraLayer
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        a_keys = [key for key in keys if ".lora_A." in key]
        ranks = {handle.get_slice(key).get_shape()[0] for key in a_keys}
        if ranks and ranks != {rank}:
            raise ValueError(f"{adapter_name} LoRA ranks {sorted(ranks)} != {rank}")
    pipe.load_lora_weights(
        str(weights.parent),
        weight_name=weights.name,
        adapter_name=adapter_name,
        local_files_only=True,
    )
    scaled = 0
    for module in pipe.transformer.modules():
        if isinstance(module, LoraLayer) and adapter_name in module.scaling:
            module.scaling[adapter_name] = alpha / rank
            scaled += 1
    return {
        "adapter": adapter_name,
        "tensors": len(keys),
        "rank": rank,
        "alpha": alpha,
        "modules": scaled,
    }


def attach_erp_detail(pipe, checkpoint_dir: Path) -> dict:
    """Install ERP detail branches and load erp_detail.safetensors.

    Metadata is read from ``checkpoint_dir/erp_adapter_metadata.json`` only
    (self-contained weight packs for open-source).
    """
    from safetensors.torch import load_file

    from panova.erp_branch import install_erp_branches

    meta_path = checkpoint_dir / "erp_adapter_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing {meta_path}. Place erp_adapter_metadata.json next to "
            "erp_detail.safetensors in the weight directory."
        )
    trained = json.loads(meta_path.read_text(encoding="utf-8"))
    sidecar = checkpoint_dir / "erp_detail.safetensors"
    if not sidecar.is_file():
        raise FileNotFoundError(sidecar)
    branch_config = {
        "detail_rank": int(trained.get("detail_rank", 16)),
        "alpha": float(trained.get("alpha", 16)),
        "dropout": float(trained.get("dropout", 0.05)),
        "tau": float(trained.get("tau", 0.08)),
    }
    meta = install_erp_branches(pipe.transformer, branch_config)
    state = load_file(str(sidecar))
    incompatible = pipe.transformer.load_state_dict(state, strict=False)
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(f"ERP mismatch: {unexpected[:8]}")
    pipe.transformer._erp_tau = float(trained.get("tau", 0.08))
    pipe._erp_struct_detail = True
    return {
        "erp_tensors": len(state),
        "detail_targets": meta["detail_target_count"],
        "tau": pipe.transformer._erp_tau,
    }


def load_distill_lora(pipe, weights: Path, rank: int, alpha: float) -> dict:
    from peft import LoraConfig
    from peft.tuners.lora.layer import LoraLayer
    from safetensors.torch import load_file

    from panova.opd_targets import default_distill_targets

    state = load_file(str(weights))
    config = LoraConfig(
        r=rank,
        lora_alpha=int(alpha),
        lora_dropout=0.0,
        init_lora_weights=False,
        target_modules=default_distill_targets(),
    )
    pipe.transformer.add_adapter(config, adapter_name="distill")
    missing, unexpected = pipe.transformer.load_state_dict(state, strict=False)
    missing = [key for key in missing if "distill" in key]
    if unexpected:
        raise RuntimeError(f"Unexpected distill keys: {unexpected[:8]}")
    if missing:
        raise RuntimeError(f"Missing distill keys: {missing[:8]}")
    for module in pipe.transformer.modules():
        if isinstance(module, LoraLayer) and "distill" in module.scaling:
            module.scaling["distill"] = alpha / rank
    active = ["default", "distill"]
    pipe.transformer.set_adapter(active)
    return {
        "adapter": "distill",
        "tensors": len(state),
        "rank": rank,
        "alpha": alpha,
        "active": active,
    }


def wrap_erp_forward(pipe, inner):
    from panova.circular import _infer_rectangular_grid
    from panova.detail_runtime import set_detail_forward_context

    def wrapped(*args, **kwargs):
        if args:
            raise TypeError("ERP wrapper requires keyword arguments")
        height, width = _infer_rectangular_grid(kwargs["img_ids"])
        text = kwargs["encoder_hidden_states"]
        set_detail_forward_context(
            pipe.transformer, kwargs["timestep"], height, width, int(text.shape[1])
        )
        return inner(*args, **kwargs)

    return wrapped


@contextmanager
def apply_circular_latent_decode(vae, fraction: int = 8) -> Iterator[None]:
    import torch
    from diffusers.models.autoencoders.vae import DecoderOutput

    original = vae.decode

    def wrapped(z, return_dict=True, generator=None):
        if z.ndim != 4:
            return original(z, return_dict=return_dict, generator=generator)
        pad = z.shape[-1] // fraction
        padded = torch.cat((z[..., -pad:], z, z[..., :pad]), dim=-1)
        decoded = original(padded, return_dict=False, generator=generator)[0]
        scale = decoded.shape[-1] // padded.shape[-1]
        crop = pad * scale
        decoded = decoded[..., crop:-crop]
        if not return_dict:
            return (decoded,)
        return DecoderOutput(sample=decoded)

    vae.decode = wrapped
    try:
        yield
    finally:
        vae.decode = original


@contextmanager
def inference_circular(pipe, crope: dict, latent_on: bool) -> Iterator[None]:
    from panova.circular import _infer_rectangular_grid, apply_circular_rope

    original = pipe.transformer.forward

    def wrapped(*args, **kwargs):
        if args:
            raise TypeError("Circular wrapper requires keyword arguments")
        _height, width = _infer_rectangular_grid(kwargs["img_ids"])
        if crope.get("enabled"):
            with apply_circular_rope(
                pipe.transformer, width, crope.get("k"), int(crope.get("width_axis", 2))
            ):
                return original(*args, **kwargs)
        return original(*args, **kwargs)

    pipe.transformer.forward = wrapped
    try:
        if latent_on:
            with apply_circular_latent_decode(pipe.vae):
                yield
        else:
            yield
    finally:
        pipe.transformer.forward = original


def load_flux_pipe(model_path: str, dtype, local_files_only: bool | None = None):
    from diffusers import Flux2KleinPipeline

    if local_files_only is None:
        local_files_only = Path(model_path).expanduser().exists()
    return Flux2KleinPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )
