"""Perspective sampling from native or canonical equirectangular images."""

import json
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .io_utils import DATA


@dataclass(frozen=True)
class Camera:
    size: tuple[int, int]
    hfov: float
    angles: tuple[tuple[float, float], ...]


CAMERAS = {
    "random20": Camera(
        (576, 576), 90, tuple(map(tuple, json.loads((DATA / "random20.json").read_text())))
    ),
    "horizon8": Camera((576, 576), 90, tuple((yaw, 0) for yaw in range(0, 360, 45))),
    "horizon4": Camera((1024, 576), 120, tuple((yaw, 0) for yaw in range(0, 360, 90))),
}


NATIVE = (4096, 2048)
CANONICAL = (2048, 1024)


def canonical(image):
    return image.resize(CANONICAL, Image.Resampling.LANCZOS)


def coordinates(hfov, angles, source_size, render_size):
    """Pixel-center rays. Tilt about local x before rotating about world y."""
    w, h = render_size
    focal = 0.5 * w / np.tan(0.5 * np.deg2rad(hfov))
    a = (np.arange(w) + 0.5 - w / 2) / focal
    b = -(np.arange(h)[:, None] + 0.5 - h / 2) / focal
    yaw, pitch = np.deg2rad(angles)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    depth = cp - sp * b
    x, y, z = cy * a + sy * depth, cp * b + sp, -sy * a + cy * depth
    norm = np.sqrt(x * x + y * y + z * z)
    longitude = np.arctan2(x / norm, z / norm)
    latitude = np.arcsin(np.clip(y / norm, -1, 1))
    width, height = source_size
    return ((longitude / (2 * np.pi) + 0.5) * width - 0.5) % width, (
        0.5 - latitude / np.pi
    ) * height - 0.5


def taps(coords):
    indices = np.floor(coords).astype(np.int32)[..., None] + np.arange(-3, 5, dtype=np.int32)
    distances = coords[..., None] - indices
    weights = np.sinc(distances) * np.sinc(distances / 4)
    return indices, weights / weights.sum(axis=-1, keepdims=True)


def sample(rgb, u, v):
    """Wrap longitude. Crossing either pole also rotates longitude by half a turn."""
    height, width = rgb.shape[:2]
    out = np.zeros((*u.shape, 3), dtype=np.float64)
    for start in range(0, len(u), 32):
        rows = slice(start, start + 32)
        ix, wx = taps(u[rows])
        iy, wy = taps(v[rows])
        for j in range(8):
            y = iy[..., j] % (2 * height)
            reflected = y >= height
            y = np.where(reflected, 2 * height - 1 - y, y)
            shift = np.where(reflected, width // 2, 0)
            for i in range(8):
                x = (ix[..., i] + shift) % width
                out[rows] += rgb[y, x] * (wy[..., j] * wx[..., i])[..., None]
    return out


def reduce_view(rgb, size, *, native=False):
    if native:
        # Native cuts were stored as lossless RGB8 before the evaluator resized them.
        tile = Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8))
        return tile.resize(size, Image.Resampling.LANCZOS)
    planes = [
        Image.fromarray(channel.astype(np.float32)).resize(size, Image.Resampling.LANCZOS)
        for channel in rgb.transpose(2, 0, 1)
    ]
    return Image.fromarray(np.rint(np.stack(planes, axis=-1)).clip(0, 255).astype(np.uint8))


class Projector:
    def __init__(self, name, device="cpu", *, native_views=False):
        self.camera = CAMERAS[name]
        self.device = device
        self.native_views = native_views
        self.samplers = {}

    def render_size(self, width):
        """Quality and aesthetics use a 90° square at one quarter of the ERP width."""
        if self.native_views:
            side = max(1, width // 4)
            return side, side
        return tuple(2 * n for n in self.camera.size)

    def __call__(self, image):
        native = self.native_views or image.size == NATIVE
        if not native:
            image = canonical(image)
        size = image.size
        render_size = self.render_size(image.width)
        rgb = np.asarray(image)
        if self.device.startswith("cuda"):
            from ._cuda import Sampler

            if size not in self.samplers:
                self.samplers[size] = Sampler(self.camera, self.device, size, render_size)
            samples = self.samplers[size](rgb)
        else:
            samples = (
                sample(rgb, *coordinates(self.camera.hfov, angles, size, render_size))
                for angles in self.camera.angles
            )
        return [reduce_view(view, self.camera.size, native=native) for view in samples]
