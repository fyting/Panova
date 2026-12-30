"""CUDA counterpart of projection.sample. Reuse the fixed camera maps across ERPs."""

import numpy as np
import torch
import triton
import triton.language as tl

from .projection import coordinates, taps


@triton.jit
def _sample(
    source,
    X,
    Y,
    WX,
    WY,
    output,
    W: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pixel = k // 3
    valid = k < N
    value = tl.full((BLOCK,), 0, tl.float64)
    for j in range(8):
        y = tl.load(Y + pixel * 8 + j, valid, other=0)
        wy = tl.load(WY + pixel * 8 + j, valid, other=0.0)
        y = (y + 2 * H) % (2 * H)
        shift = tl.where(y >= H, W // 2, 0)
        y = tl.where(y >= H, 2 * H - 1 - y, y)
        for i in range(8):
            x = tl.load(X + pixel * 8 + i, valid, other=0)
            wx = tl.load(WX + pixel * 8 + i, valid, other=0.0)
            x = (x + shift + W) % W
            channel = (y * W + x) * 3 + k % 3
            color = tl.load(source + channel, valid, other=0).to(tl.float64)
            value = value + color * (wy * wx)
    tl.store(output + k, value, valid)


class Sampler:
    def __init__(self, camera, device, source_size, render_size):
        self.device = device
        w, h = render_size
        self.shape = (h, w, 3)
        self.maps = []
        for angles in camera.angles:
            u, v = coordinates(camera.hfov, angles, source_size, render_size)
            ix, wx = taps(u)
            iy, wy = taps(v)
            self.maps.append(
                tuple(
                    torch.as_tensor(np.ascontiguousarray(a), device=device)
                    for a in (ix, iy, wx, wy)
                )
            )

    def __call__(self, rgb):
        with torch.cuda.device(self.device):
            source = torch.tensor(rgb, device=self.device)
            out = torch.empty(self.shape, dtype=torch.float64, device=self.device)
            for maps in self.maps:
                _sample[(triton.cdiv(out.numel(), 256),)](
                    source,
                    *maps,
                    out,
                    rgb.shape[1],
                    rgb.shape[0],
                    out.numel(),
                    256,
                    enable_fp_fusion=False,
                )
                yield out.cpu().numpy()
