"""Set the detail-v1 sigma gate on the module the forward hooks close over."""

from __future__ import annotations

import torch


def erp_owner(model):
    """Walk FSDP wrappers to the Flux2 module that owns the detail hooks."""
    current = model
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "_erp_detail_enabled", False):
            return current
        inner = getattr(current, "_fsdp_wrapped_module", None)
        if inner is None:
            inner = getattr(current, "module", None)
        if inner is None or inner is current:
            break
        current = inner
    return None


def set_detail_forward_context(model, timestep, token_height: int, token_width: int, text_length: int) -> None:
    """timestep is the sigma in [0, 1] passed to the transformer, one value per batch row."""
    owner = erp_owner(model)
    if owner is None:
        return
    sigma = timestep.detach().reshape(-1).float()
    if getattr(owner, "_erp_teacher_zero_detail", False):
        gate = torch.zeros_like(sigma)
    else:
        from panova.detail_gate import detail_strength

        gate = detail_strength(sigma, float(getattr(owner, "_erp_tau", 0.08)))
    owner._erp_sigma = sigma
    owner._erp_token_height = int(token_height)
    owner._erp_token_width = int(token_width)
    owner._erp_text_length = int(text_length)
    owner._erp_gate_detail = gate[:, None, None]
