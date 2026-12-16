"""Raw VAE latent ↔ BN-normalized student I/O (FLUX.2 pack layout)."""
from __future__ import annotations


def patchify_latents(latents):
    batch, channels, height, width = latents.shape
    latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(batch, channels * 4, height // 2, width // 2)


def unpatchify_latents(latents):
    batch, channels, height, width = latents.shape
    latents = latents.reshape(batch, channels // 4, 2, 2, height, width)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(batch, channels // 4, height * 2, width * 2)


def bn_stats(vae, device, dtype):
    import torch

    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        device=device, dtype=dtype
    )
    return mean, std


def raw_vae_to_student_source(latents_raw, mean, std):
    """raw [1,32,H,W] -> BN-normalized 32ch source."""
    packed = patchify_latents(latents_raw)
    packed_norm = (packed - mean) / std
    return unpatchify_latents(packed_norm).contiguous()


def student_out_to_raw_vae(latents_norm, mean, std):
    """BN-normalized 32ch 8k -> raw VAE decoder input."""
    packed = patchify_latents(latents_norm)
    return unpatchify_latents(packed * std + mean).contiguous()
