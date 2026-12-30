"""Seam continuity at the original longitude origin, with no yaw search."""

from math import gcd

import numpy as np
from PIL import Image


def periodic_resize(image, size=(1024, 512)):
    """Extend longitude by an integer number of both input and output pixels."""
    if image.size == size:
        return image
    width, target = image.width, size[0]
    pad = 8 * (width // gcd(width, target))
    border = pad * target // width
    columns = np.arange(-pad, width + pad) % width
    wrapped = Image.fromarray(np.asarray(image)[:, columns])
    resized = wrapped.resize((target + 2 * border, size[1]), Image.Resampling.LANCZOS)
    return resized.crop((border, 0, border + target, size[1]))


def seam(image):
    rgb = np.asarray(periodic_resize(image), dtype=np.float32) / 255
    strip = np.concatenate([rgb[:, -3:], rgb[:, :3]], axis=1)
    gray = 0.299 * strip[..., 0] + 0.587 * strip[..., 1] + 0.114 * strip[..., 2]
    padded = np.pad(gray, ((1, 1), (0, 0)))
    diff = padded[:, 2:] - padded[:, :-2]
    # Unscaled Scharr-x. Two seam responses are normalized by their own neighbors.
    g = np.abs(3 * diff[:-2] + 10 * diff[1:-1] + 3 * diff[2:])
    ds = 0.5 * (g[:, 1] / (g[:, 0] + 0.1) + g[:, 2] / (g[:, 3] + 0.1))
    return {"cyclic_ds": float(ds.mean()), "rgb_l1": float(np.abs(rgb[:, 0] - rgb[:, -1]).mean())}
