"""Pad → single-step residual prediction → crop."""
from __future__ import annotations

DEFAULT_HFF = 0.7
DEFAULT_GUIDANCE = 1.0
DEFAULT_LATENT_PAD = 16
DEFAULT_SEED = 0
OUT_LATENT_HW = (512, 1024)  # 8k ERP / 8
EXPECTED_4K = (1, 32, 256, 512)
EXPECTED_8K = (1, 32, 512, 1024)


def circular_pad_width(latents, pad: int):
    import torch

    if pad <= 0:
        return latents
    if pad % 4:
        raise ValueError("latent_pad must be a multiple of 4")
    return torch.cat([latents[..., -pad:], latents, latents[..., :pad]], dim=-1)


def crop_after_2x(latents_8k, pad: int, width: int = OUT_LATENT_HW[1]):
    if pad <= 0:
        return latents_8k
    return latents_8k[..., 2 * pad : 2 * pad + width].contiguous()


def upscale_4k_latent_to_8k(
    student,
    latents_4k,
    *,
    bn_mean,
    bn_std,
    hff: float = DEFAULT_HFF,
    guidance: float = DEFAULT_GUIDANCE,
    latent_pad: int = DEFAULT_LATENT_PAD,
    seed: int = DEFAULT_SEED,
    device=None,
):
    """
    Args:
        latents_4k: raw VAE latent [1,32,256,512] or [32,256,512]
    Returns:
        raw VAE 8k latent [1,32,512,1024] on CPU float32
    """
    import torch

    from panova.detailer_8k.bridge import raw_vae_to_student_source, student_out_to_raw_vae
    from panova.detailer_8k.model import LATENT_CHANNELS
    from panova.detailer_8k.student import seeded_noise, upscale_single_step

    if device is None:
        device = next(student.parameters()).device

    x = latents_4k
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if tuple(x.shape) != EXPECTED_4K:
        raise ValueError(f"expected 4k latent {EXPECTED_4K}, got {tuple(x.shape)}")
    x = x.to(dtype=torch.float32)
    pad = int(latent_pad)
    x = circular_pad_width(x, pad)
    source = raw_vae_to_student_source(x, bn_mean, bn_std)
    del x
    source_dev = source.to(device=device, dtype=torch.bfloat16)
    del source

    hff_t = torch.full((1,), float(hff), device=device, dtype=torch.float32)
    guidance_t = torch.full((1,), float(guidance), device=device, dtype=torch.float32)
    seeds = torch.tensor([int(seed)], device=device, dtype=torch.int64)
    noise = seeded_noise(seeds, (LATENT_CHANNELS, *OUT_LATENT_HW), device)
    if pad:
        noise = torch.cat([noise[..., -2 * pad :], noise, noise[..., : 2 * pad]], dim=-1)

    out = upscale_single_step(student, source_dev, hff_t, guidance_t, noise)
    out = crop_after_2x(out, pad, OUT_LATENT_HW[1])
    raw = student_out_to_raw_vae(out.float().cpu(), bn_mean, bn_std)
    if tuple(raw.shape) != EXPECTED_8K:
        raise RuntimeError(f"unexpected 8k latent {tuple(raw.shape)}, want {EXPECTED_8K}")
    return raw
