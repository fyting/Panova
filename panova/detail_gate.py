"""Detail LoRA strength on a normalized flow-matching sigma."""

from __future__ import annotations

import torch


def detail_strength(sigma: torch.Tensor, tau: float = 0.08) -> torch.Tensor:
    """Smooth gate in [0, 1]. sigma=1 is 0; the value rises toward 1 as sigma falls.

    This is the stage reliability curve g(sigma) = 1 - exp(-((1-sigma)/tau)^2).
    It is defined for any sigma in [0, 1], including the 1000-step training schedule.
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    values = sigma.float()
    return -torch.expm1(-((1.0 - values) / float(tau)).square())
