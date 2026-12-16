from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterator

import torch


def _column_indices(width: int, padding_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    left = torch.arange(-padding_tokens, 0, device=device).remainder(width)
    right = torch.arange(0, padding_tokens, device=device).remainder(width)
    return left, right


def circular_pad_4d(latents: torch.Tensor, padding_tokens: int) -> torch.Tensor:
    """Pad [B,C,H,W] by copying columns periodically on both sides."""
    if latents.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(latents.shape)}")
    if padding_tokens == 0:
        return latents
    width = latents.shape[-1]
    left_idx, right_idx = _column_indices(width, padding_tokens, latents.device)
    return torch.cat(
        [latents.index_select(-1, left_idx), latents, latents.index_select(-1, right_idx)], dim=-1
    )


def circular_pad_ids(
    image_ids: torch.Tensor,
    height: int,
    width: int,
    padding_tokens: int,
    mode: str,
) -> torch.Tensor:
    """Pad FLUX.2 [T,H,W,L] ids using DiT360-copy or continuous coordinates."""
    if image_ids.ndim != 3 or image_ids.shape[-1] != 4:
        raise ValueError(f"Expected ids [B,N,4], got {tuple(image_ids.shape)}")
    if image_ids.shape[1] != height * width:
        raise ValueError("image_ids do not match the provided height/width")
    if padding_tokens == 0:
        return image_ids
    if mode not in {"dit360", "continuous"}:
        raise ValueError(f"Unknown position-id mode: {mode}")

    batch = image_ids.shape[0]
    ids_grid = image_ids.reshape(batch, height, width, 4)
    left_idx, right_idx = _column_indices(width, padding_tokens, image_ids.device)
    left = ids_grid.index_select(2, left_idx).clone()
    right = ids_grid.index_select(2, right_idx).clone()

    if mode == "continuous":
        id_dtype = image_ids.dtype
        left_w = torch.arange(-padding_tokens, 0, device=image_ids.device, dtype=id_dtype)
        right_w = torch.arange(width, width + padding_tokens, device=image_ids.device, dtype=id_dtype)
        left[..., 2] = left_w.view(1, 1, -1)
        right[..., 2] = right_w.view(1, 1, -1)

    return torch.cat([left, ids_grid, right], dim=2).reshape(batch, height * (width + 2 * padding_tokens), 4)


def prepare_circular_transformer_inputs(
    noisy_latents: torch.Tensor,
    image_ids: torch.Tensor,
    padding_tokens: int,
    position_id_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Pad spatial latents and return packed tokens, padded ids, and original H/W."""
    batch, channels, height, width = noisy_latents.shape
    padded = circular_pad_4d(noisy_latents, padding_tokens)
    packed = padded.reshape(batch, channels, -1).permute(0, 2, 1)
    padded_ids = circular_pad_ids(
        image_ids,
        height=height,
        width=width,
        padding_tokens=padding_tokens,
        mode=position_id_mode,
    )
    return packed, padded_ids, (height, width)


def crop_circular_prediction(
    packed_prediction: torch.Tensor,
    height: int,
    width: int,
    padding_tokens: int,
) -> torch.Tensor:
    """Crop padded prediction and unpack it to [B,C,H,W]."""
    batch, _, channels = packed_prediction.shape
    padded_width = width + 2 * padding_tokens
    expected = height * padded_width
    if packed_prediction.shape[1] != expected:
        raise ValueError(f"Expected {expected} image tokens, got {packed_prediction.shape[1]}")
    grid = packed_prediction.reshape(batch, height, padded_width, channels)
    if padding_tokens:
        grid = grid[:, :, padding_tokens : padding_tokens + width]
    return grid.permute(0, 3, 1, 2).contiguous()


def split_canvas_ref_ids(image_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split Flux2 img_ids into canvas (T==0) and optional reference tokens (T!=0).

    Official TI2I concatenates canvas latent ids (T=0) with reference ids
    (T=10+10*i from ``_prepare_image_ids``) along the sequence dimension.
    """
    if image_ids.ndim != 3 or image_ids.shape[-1] != 4:
        raise ValueError(f"Expected ids [B,N,4], got {tuple(image_ids.shape)}")
    t0 = image_ids[0, :, 0]
    canvas_mask = t0 == 0
    if not bool(canvas_mask.any()):
        raise ValueError("No canvas image ids with T==0")
    # Official concat puts canvas first; require a contiguous T==0 prefix so
    # hidden_states[:, :canvas_n] aligns with canvas_ids.
    canvas_n = int(canvas_mask.sum().item())
    if not bool(canvas_mask[:canvas_n].all()) or bool(canvas_mask[canvas_n:].any()):
        raise ValueError("Canvas ids (T==0) must form a contiguous prefix of img_ids")
    canvas_ids = image_ids[:, :canvas_n]
    if canvas_n == image_ids.shape[1]:
        return canvas_ids, None
    return canvas_ids, image_ids[:, canvas_n:]


def _infer_rectangular_grid(image_ids: torch.Tensor) -> tuple[int, int]:
    """Infer packed (H,W) from canvas ids only (supports TI2I canvas|ref concat)."""
    canvas_ids, _ = split_canvas_ref_ids(image_ids)
    ids = canvas_ids[0]
    h_values = torch.unique(ids[:, 1])
    w_values = torch.unique(ids[:, 2])
    height, width = h_values.numel(), w_values.numel()
    if height * width != ids.shape[0]:
        raise ValueError("Circular inference requires rectangular canvas image ids (T==0)")
    return int(height), int(width)


@contextmanager
def circular_transformer_forward(
    transformer: torch.nn.Module,
    padding_tokens: int = 1,
    position_id_mode: str = "dit360",
) -> Iterator[None]:
    """Temporarily wrap a FLUX.2 transformer's forward pass for panorama inference.

    The scheduler keeps the central latent canvas. At every denoising step the
    wrapper recreates periodic context columns, applies matching position ids,
    and crops the transformer prediction before the scheduler update.

    Official TI2I may append reference tokens after the canvas; only the canvas
    segment is circular-padded. Reference tokens pass through unchanged.
    """
    if padding_tokens == 0:
        yield
        return

    original_forward = transformer.forward

    def wrapped_forward(*args: Any, **kwargs: Any):
        if args:
            raise TypeError("Circular FLUX.2 wrapper requires keyword arguments")
        hidden_states = kwargs["hidden_states"]
        image_ids = kwargs["img_ids"]
        canvas_ids, ref_ids = split_canvas_ref_ids(image_ids)
        height, width = _infer_rectangular_grid(canvas_ids)
        batch, token_count, channels = hidden_states.shape
        canvas_n = height * width
        if token_count < canvas_n:
            raise ValueError(
                f"Expected at least {canvas_n} tokens for canvas {height}x{width}, got {token_count}"
            )
        if token_count > canvas_n and ref_ids is None:
            raise ValueError(
                f"Extra {token_count - canvas_n} tokens without reference img_ids"
            )
        if ref_ids is not None and token_count != canvas_n + ref_ids.shape[1]:
            raise ValueError(
                f"Token count {token_count} != canvas {canvas_n} + ref {ref_ids.shape[1]}"
            )

        canvas_states = hidden_states[:, :canvas_n]
        ref_states = hidden_states[:, canvas_n:] if token_count > canvas_n else None
        spatial = canvas_states.permute(0, 2, 1).reshape(batch, channels, height, width)
        packed, padded_ids, _ = prepare_circular_transformer_inputs(
            spatial, canvas_ids, padding_tokens, position_id_mode
        )
        call_kwargs = dict(kwargs)
        if ref_states is not None and ref_ids is not None:
            call_kwargs["hidden_states"] = torch.cat([packed, ref_states], dim=1)
            call_kwargs["img_ids"] = torch.cat([padded_ids, ref_ids], dim=1)
        else:
            call_kwargs["hidden_states"] = packed
            call_kwargs["img_ids"] = padded_ids
        result = original_forward(**call_kwargs)
        if call_kwargs.get("return_dict", True):
            raise ValueError("Circular wrapper currently requires return_dict=False")
        padded_canvas_n = height * (width + 2 * padding_tokens)
        prediction = crop_circular_prediction(
            result[0][:, :padded_canvas_n], height, width, padding_tokens
        )
        prediction = prediction.flatten(2).permute(0, 2, 1)
        return (prediction, *result[1:])

    transformer.forward = wrapped_forward
    try:
        yield
    finally:
        transformer.forward = original_forward


def resolve_circular_rope_k(width_axis_dim: int, k: int | None) -> int:
    """High-frequency width-axis pairs. FLUX.2 width axis has 16 pairs; default K is 8."""
    if width_axis_dim <= 0 or width_axis_dim % 2:
        raise ValueError(f"RoPE axis dimension must be a positive even number, got {width_axis_dim}")
    pair_count = width_axis_dim // 2
    if k is None:
        return pair_count // 2
    k = int(k)
    if not 0 <= k <= pair_count:
        raise ValueError(f"C-RoPE K must be in [0, {pair_count}] for axis dim {width_axis_dim}, got {k}")
    return k


def circular_rope_frequencies(
    theta: float,
    dim: int,
    width: int,
    k: int | None,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SHERPA periodic frequencies. ``width`` is the packed token period."""
    if width <= 0:
        raise ValueError(f"Packed-token width must be positive, got {width}")
    k = resolve_circular_rope_k(dim, k)
    device = device or torch.device("cpu")
    exponent = torch.arange(0, dim, 2, dtype=dtype, device=device) / dim
    original = 1.0 / (float(theta) ** exponent)
    harmonics = torch.round(original * float(width) / (2.0 * math.pi)).to(torch.int64).clamp_min(1)
    updated = original.clone()
    if k:
        updated[:k] = 2.0 * math.pi * harmonics[:k].to(dtype) / float(width)
    return original, updated, harmonics


def circular_rope_pos_embed(
    pos_embed: Any,
    ids: torch.Tensor,
    width: int,
    k: int | None,
    *,
    width_axis: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FLUX.2 PosEmbed with C-RoPE on the width axis only."""
    if ids.ndim != 2:
        raise ValueError(f"Expected [S, axes] ids, got {tuple(ids.shape)}")
    axes_dim = tuple(int(x) for x in pos_embed.axes_dim)
    if not 0 <= width_axis < len(axes_dim):
        raise ValueError(f"width_axis={width_axis} is outside axes_dim={axes_dim}")
    if ids.shape[-1] < len(axes_dim):
        raise ValueError(f"Expected at least {len(axes_dim)} id axes, got {ids.shape[-1]}")

    pos = ids.float()
    freqs_dtype = torch.float32 if ids.device.type in {"mps", "npu"} else torch.float64
    cos_out = []
    sin_out = []
    for axis, dim in enumerate(axes_dim):
        if axis == width_axis:
            _, frequencies, _ = circular_rope_frequencies(
                pos_embed.theta, dim, width, k, device=ids.device, dtype=freqs_dtype
            )
        else:
            exponent = torch.arange(0, dim, 2, dtype=freqs_dtype, device=ids.device) / dim
            frequencies = 1.0 / (float(pos_embed.theta) ** exponent)
        phases = torch.outer(pos[..., axis], frequencies)
        cos_out.append(phases.cos().repeat_interleave(2, dim=1, output_size=dim).float())
        sin_out.append(phases.sin().repeat_interleave(2, dim=1, output_size=dim).float())
    return torch.cat(cos_out, dim=-1).to(ids.device), torch.cat(sin_out, dim=-1).to(ids.device)


def _iter_t_segments(ids: torch.Tensor) -> list[tuple[int, int]]:
    """Contiguous [start, end) runs with equal T (axis 0)."""
    if ids.ndim != 2 or ids.shape[0] == 0:
        raise ValueError(f"Expected non-empty [S, axes] ids, got {tuple(ids.shape)}")
    t = ids[:, 0]
    segments: list[tuple[int, int]] = []
    start = 0
    n = int(ids.shape[0])
    while start < n:
        end = start + 1
        while end < n and bool(t[end] == t[start]):
            end += 1
        segments.append((start, end))
        start = end
    return segments


def _infer_segment_grid(seg_ids: torch.Tensor, width_axis: int = 2) -> tuple[int, int]:
    """Infer rectangular (H, W) for one T-segment of packed ids."""
    h_axis = 1
    h_values = torch.unique(seg_ids[:, h_axis])
    w_values = torch.unique(seg_ids[:, width_axis])
    height, width = int(h_values.numel()), int(w_values.numel())
    if height * width != seg_ids.shape[0]:
        raise ValueError(
            f"C-RoPE segment is not rectangular: H={height} W={width} tokens={seg_ids.shape[0]}"
        )
    return height, width


def circular_rope_pos_embed_segmented(
    pos_embed: Any,
    ids: torch.Tensor,
    k: int | None,
    *,
    width_axis: int = 2,
    canvas_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """C-RoPE per T-segment so canvas and each reference use their own packed width.

    Official TI2I concatenates canvas (T==0) with reference ids (T=10,20,...). A single
    global period (canvas W) mis-encodes panorama references; each segment gets
    ``period = unique(W)`` of that segment. For a lone canvas segment, ``canvas_width``
    may override the inferred period (T2P path).
    """
    if ids.ndim != 2:
        raise ValueError(f"Expected [S, axes] ids, got {tuple(ids.shape)}")
    segments = _iter_t_segments(ids)
    cos_parts: list[torch.Tensor] = []
    sin_parts: list[torch.Tensor] = []
    for start, end in segments:
        seg = ids[start:end]
        _height, width = _infer_segment_grid(seg, width_axis=width_axis)
        # Optional override only for a pure T2P / single-segment call.
        if canvas_width is not None and len(segments) == 1:
            width = int(canvas_width)
        cos, sin = circular_rope_pos_embed(pos_embed, seg, width, k, width_axis=width_axis)
        cos_parts.append(cos)
        sin_parts.append(sin)
    return torch.cat(cos_parts, dim=0), torch.cat(sin_parts, dim=0)


@contextmanager
def apply_circular_rope(
    transformer: torch.nn.Module,
    width: int,
    k: int | None,
    width_axis: int = 2,
) -> Iterator[None]:
    """Rewrite image-token RoPE for one forward. Text ids keep the original frequencies.

    Image ids may be canvas-only or TI2I ``[canvas | ref...]``. Width-axis C-RoPE uses
    each T-segment's own packed width; ``width`` is the canvas period hint for T2P.
    """
    owner = transformer
    seen: set[int] = set()
    while id(owner) not in seen:
        seen.add(id(owner))
        if getattr(owner, "pos_embed", None) is not None:
            break
        inner = getattr(owner, "_fsdp_wrapped_module", None)
        if inner is None:
            inner = getattr(owner, "module", None)
        if inner is None or inner is owner:
            break
        owner = inner
    pos_embed = getattr(owner, "pos_embed", None)
    if pos_embed is None or not hasattr(pos_embed, "forward"):
        raise ValueError("C-RoPE requires transformer.pos_embed")
    original = pos_embed.forward

    def wrapped(ids: torch.Tensor):
        if ids.ndim == 3:
            ids = ids[0]
        if ids.ndim != 2 or ids.shape[-1] <= width_axis or torch.unique(ids[:, width_axis]).numel() <= 1:
            return original(ids)
        return circular_rope_pos_embed_segmented(
            pos_embed,
            ids,
            k,
            width_axis=width_axis,
            canvas_width=width,
        )

    pos_embed.forward = wrapped
    try:
        yield
    finally:
        pos_embed.forward = original


def encode_circular_latents(vae: torch.nn.Module, pixel_values: torch.Tensor, fraction: int = 8) -> torch.Tensor:
    """Pad ERP pixels by width/fraction, encode, then crop back to the unpadded latent width.

    Matches inference circular latent decode: a pixel pad of W/8 becomes latent_width/8 columns.
    """
    if pixel_values.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(pixel_values.shape)}")
    if fraction < 1:
        raise ValueError(f"circular latent fraction must be positive, got {fraction}")
    width = pixel_values.shape[-1]
    if width % fraction:
        raise ValueError(f"pixel width {width} is not divisible by circular latent fraction {fraction}")
    pad = width // fraction
    if pad < 1:
        raise ValueError(f"circular latent pad is empty for pixel width {width}")
    padded = torch.cat((pixel_values[..., -pad:], pixel_values, pixel_values[..., :pad]), dim=-1)
    latent = vae.encode(padded).latent_dist.mode()
    if latent.ndim != 4 or padded.shape[-1] % latent.shape[-1]:
        raise RuntimeError(
            f"VAE latent width {latent.shape[-1]} does not divide padded pixel width {padded.shape[-1]}"
        )
    scale = padded.shape[-1] // latent.shape[-1]
    if pad % scale:
        raise RuntimeError(f"pixel pad {pad} is not divisible by VAE scale {scale}")
    crop = pad // scale
    return latent[..., crop:-crop]

