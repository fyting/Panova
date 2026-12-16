"""Full-width VAE strip decode for ERP latents (1k / 2k / 4k / 8k).

After circular width padding (fraction=8), native canvases look like:
  1k 512×1024   → latent H×W = 64×160
  2k 1024×2048  → latent H×W = 128×320
  4k 2048×4096  → latent H×W = 256×640
  8k 4096×8192  → latent H×W = 512×1280 (padded); raw 512×1024 before pad

Default install (no strip args): heights ≤128 one pass; H=256 uses three
overlapping strips of 128 (4k path). For 8k use strip_height=256, overlap=128.
"""
from __future__ import annotations


def strip_rows_for_height(
    latent_height: int, strip_height: int, overlap_rows: int
) -> list[tuple[int, int]]:
    if strip_height <= 0 or overlap_rows < 0 or overlap_rows >= strip_height:
        raise ValueError(f"bad strip/overlap: strip={strip_height} overlap={overlap_rows}")
    if latent_height < strip_height:
        raise ValueError(f"latent_height {latent_height} < strip_height {strip_height}")
    stride = strip_height - overlap_rows
    rows: list[tuple[int, int]] = []
    top = 0
    while True:
        bottom = top + strip_height
        if bottom > latent_height:
            top = max(0, latent_height - strip_height)
            bottom = latent_height
            if not rows or rows[-1] != (top, bottom):
                rows.append((top, bottom))
            break
        rows.append((top, bottom))
        if bottom == latent_height:
            break
        top += stride
    return rows


def _strip_rows(height: int) -> tuple[list[tuple[int, int]], int]:
    """Legacy 4k-friendly helper: strip=128, overlap=64 when height>128."""
    if height <= 0:
        raise ValueError(f"latent height must be positive, got {height}")
    if height <= 128:
        return [(0, height)], 0
    strip = 128
    overlap = 64
    return strip_rows_for_height(height, strip, overlap), overlap


def install_strip_decode(
    vae,
    *,
    verbose: bool = False,
    latent_height: int | None = None,
    strip_height: int | None = None,
    overlap_rows: int | None = None,
):
    """Replace ``vae._decode`` with full-width horizontal strips. Do not enable tiling.

    If strip_height/overlap_rows are omitted, uses the legacy ≤4k schedule.
    For 8k detailer decode pass strip_height=256, overlap_rows=128, latent_height=512.
    """
    from diffusers.models.autoencoders.vae import DecoderOutput
    import torch

    def blend_rows(upper, lower, extent: int):
        weight = torch.arange(extent, device=lower.device, dtype=lower.dtype) / extent
        weight = weight.view(1, 1, extent, 1)
        return upper * (1 - weight) + lower * weight

    fixed = strip_height is not None and overlap_rows is not None and latent_height is not None
    if fixed:
        strips = strip_rows_for_height(int(latent_height), int(strip_height), int(overlap_rows))
        fixed_overlap = int(overlap_rows)
    else:
        strips = None
        fixed_overlap = None

    def _decode(z, return_dict=True):
        if z.ndim != 4 or z.shape[2] <= 0 or z.shape[3] % 8:
            raise RuntimeError(
                f"strip decode expected 4D latent with H>0 and W divisible by 8, got {tuple(z.shape)}"
            )
        height = int(z.shape[2])
        if fixed:
            if height != int(latent_height):
                raise RuntimeError(
                    f"strip decode expects latent height {latent_height}, got {height}"
                )
            strip_rows = strips
            overlap = fixed_overlap
        else:
            strip_rows, overlap = _strip_rows(height)
        pieces = []
        for top, bottom in strip_rows:
            tile = z[:, :, top:bottom, :]
            if vae.post_quant_conv is not None:
                tile = vae.post_quant_conv(tile)
            pieces.append(vae.decoder(tile))
            if verbose:
                print(
                    f"strip latent {top}:{bottom} -> pixels "
                    f"{pieces[-1].shape[-2]}x{pieces[-1].shape[-1]}",
                    flush=True,
                )
        first_span = strip_rows[0][1] - strip_rows[0][0]
        scale = pieces[0].shape[2] // first_span
        canvas = pieces[0].new_zeros(
            z.shape[0], pieces[0].shape[1], height * scale, z.shape[3] * scale
        )
        if len(pieces) == 1:
            canvas[:, :, : pieces[0].shape[2]] = pieces[0]
        else:
            ov = overlap * scale
            canvas[:, :, 0 : pieces[0].shape[2]] = pieces[0]
            for piece, (top, bottom) in zip(pieces[1:], strip_rows[1:]):
                start = top * scale
                canvas[:, :, start : start + ov] = blend_rows(
                    canvas[:, :, start : start + ov],
                    piece[:, :, 0:ov],
                    ov,
                )
                canvas[:, :, start + ov : bottom * scale] = piece[:, :, ov:]
        if verbose:
            print(
                f"strip canvas {canvas.shape[-2]}x{canvas.shape[-1]} "
                f"strips={strip_rows} overlap_rows={overlap} scale={scale}",
                flush=True,
            )
        if not return_dict:
            return (canvas,)
        return DecoderOutput(sample=canvas)

    vae.use_tiling = False
    vae._decode = _decode
    return strips if fixed else None


def decode_circular_strips(
    vae,
    latents,
    *,
    strip_height: int = 256,
    overlap_rows: int = 128,
    circular_fraction: int = 8,
):
    """Circular-pad width, strip-decode, crop pad. latents: [1,32,H,W]."""
    import torch
    from contextlib import contextmanager
    from diffusers.models.autoencoders.vae import DecoderOutput

    height = int(latents.shape[-2])
    width = int(latents.shape[-1])
    pad = width // circular_fraction
    install_strip_decode(
        vae,
        latent_height=height,
        strip_height=strip_height,
        overlap_rows=overlap_rows,
    )

    @contextmanager
    def _circular():
        original = vae.decode

        def wrapped(z, return_dict=True, generator=None):
            if z.ndim != 4:
                return original(z, return_dict=return_dict, generator=generator)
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

    with _circular():
        recon = vae.decode(latents, return_dict=False)[0]
    return recon
