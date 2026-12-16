"""Panova Detailer: one-step residual student (this release: 4K latent → 8192×4096)."""

from panova.detailer_8k.load import load_student
from panova.detailer_8k.protocol import upscale_4k_latent_to_8k

__all__ = ["load_student", "upscale_4k_latent_to_8k"]
