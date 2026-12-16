"""Cube-face inpaint/outpaint masks on the panorama canvas."""
from __future__ import annotations

import numpy as np
import torch

FACES = ("front", "right", "back", "left")
TASKS = ("t2i", "inpaint", "outpaint")

_FACE_CACHE: dict[tuple[int, int, str], np.ndarray] = {}


def cube_face_mask(height: int, width: int, face: str) -> np.ndarray:
    """Boolean ERP mask. True means this pixel belongs to one horizontal cube face."""
    if height <= 0 or width != 2 * height or face not in FACES:
        raise ValueError("Expected positive 2:1 ERP dimensions and a horizontal face")
    key = (height, width, face)
    cached = _FACE_CACHE.get(key)
    if cached is not None:
        return cached
    longitude = (np.arange(width) + 0.5) * (2 * np.pi / width) - np.pi
    latitude = np.pi / 2 - (np.arange(height) + 0.5) * np.pi / height
    x = np.cos(latitude[:, None]) * np.sin(longitude[None, :])
    y = np.broadcast_to(np.sin(latitude[:, None]), (height, width))
    z = np.cos(latitude[:, None]) * np.cos(longitude[None, :])
    # Dominant axis is a deterministic tie-break, so the four faces never overlap.
    axis = np.argmax(np.stack([np.abs(x), np.abs(y), np.abs(z)]), axis=0)
    if face == "front":
        selected = (axis == 2) & (z > 0)
    elif face == "back":
        selected = (axis == 2) & (z < 0)
    elif face == "right":
        selected = (axis == 0) & (x > 0)
    else:
        selected = (axis == 0) & (x < 0)
    selected = np.ascontiguousarray(selected)
    _FACE_CACHE[key] = selected
    return selected


def batch_unknown_mask(
    height: int,
    width: int,
    task: str,
    faces: list[str],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """1 means the edit target. t2i marks the whole canvas unknown and is unused."""
    if task not in TASKS:
        raise ValueError(f"Unknown edit task: {task}")
    if task == "t2i":
        return torch.ones(len(faces), 1, height, width, device=device, dtype=dtype)
    masks = []
    for face in faces:
        selected = cube_face_mask(height, width, face)
        unknown = selected if task == "inpaint" else ~selected
        masks.append(torch.from_numpy(np.ascontiguousarray(unknown)))
    return torch.stack(masks, dim=0).unsqueeze(1).to(device=device, dtype=dtype)


def region_masks(valid: torch.Tensor, unknown: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect the cube mask with real pixels. Invalid pixels belong to neither region."""
    if valid.shape != unknown.shape:
        raise ValueError(f"valid {tuple(valid.shape)} does not match unknown {tuple(unknown.shape)}")
    known = valid * (1.0 - unknown)
    generate = valid * unknown
    return known, generate


def condition_pixels(
    pixels: torch.Tensor,
    valid: torch.Tensor,
    unknown: torch.Tensor,
    fill_rgb: list[int] | tuple[int, int, int],
) -> torch.Tensor:
    """Show the original RGB only where the pixel is valid and known. Everything else is gray."""
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError(f"Expected [B,3,H,W] pixels, got {tuple(pixels.shape)}")
    if valid.shape[0] != pixels.shape[0] or unknown.shape != valid.shape:
        raise ValueError("Condition mask batch does not match the image batch")
    known, _ = region_masks(valid, unknown)
    keep = known.to(dtype=pixels.dtype)
    fill = pixels.new_tensor([float(channel) / 127.5 - 1.0 for channel in fill_rgb]).view(1, 3, 1, 1)
    return pixels * keep + fill * (1.0 - keep)
