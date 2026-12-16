"""ERP detail-v1 branch helpers (copied from parent train_detail_lora.py)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from diffusers import Flux2Transformer2DModel

from panova.detail_gate import detail_strength


def _spherical_pad(grid: torch.Tensor, pad: int) -> torch.Tensor:
    if pad <= 0:
        return grid
    _, _, _, width = grid.shape
    top = torch.roll(grid[:, :, :pad].flip(2), shifts=width // 2, dims=3)
    bottom = torch.roll(grid[:, :, -pad:].flip(2), shifts=width // 2, dims=3)
    grid = torch.cat([top, grid, bottom], dim=2)
    return torch.cat([grid[:, :, :, -pad:], grid, grid[:, :, :, :pad]], dim=3)


def _image_token_slice(
    x: torch.Tensor,
    token_height: int | None,
    token_width: int | None,
    text_length: int,
) -> tuple[int, int] | None:
    if x.ndim != 3 or not token_height or not token_width:
        return None
    image_length = int(token_height) * int(token_width)
    sequence_length = x.shape[1]
    if sequence_length == image_length:
        return 0, image_length
    if text_length > 0 and sequence_length >= text_length + image_length:
        return text_length, text_length + image_length
    return None


class ERPBranchLoRA(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dropout: float, use_local: bool):
        super().__init__()
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.use_local = bool(use_local)
        self.local = nn.Conv2d(rank, rank, kernel_size=3, groups=rank, bias=False) if use_local else None
        nn.init.normal_(self.down.weight, std=1.0 / max(1, rank))
        nn.init.zeros_(self.up.weight)
        if self.local is not None:
            nn.init.zeros_(self.local.weight)

    def forward(self, x: torch.Tensor, token_height: int | None = None, token_width: int | None = None) -> torch.Tensor:
        x = x.to(dtype=self.down.weight.dtype)
        z = self.down(self.dropout(x))
        if self.local is not None and token_height and token_width and z.shape[1] == token_height * token_width:
            bsz, _, channels = z.shape
            grid = z.reshape(bsz, token_height, token_width, channels).permute(0, 3, 1, 2)
            grid = _spherical_pad(grid, 1)
            local = self.local(grid)
            z = z + local.permute(0, 2, 3, 1).reshape(bsz, -1, channels)
        return self.up(z) * self.scale


def install_erp_branches(transformer: Flux2Transformer2DModel, branch_config: dict[str, Any]) -> dict[str, Any]:
    detail_rank = int(branch_config.get("detail_rank", 16))
    alpha = float(branch_config.get("alpha", 16))
    dropout = float(branch_config.get("dropout", 0.05))
    tau = float(branch_config.get("tau", 0.08))
    if tau <= 0:
        raise ValueError(f"erp_lora.tau must be positive, got {tau}")

    candidates = []
    for name, module in list(transformer.named_modules()):
        if name.endswith("erp_detail") or ".erp_detail." in name:
            continue
        if hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError("No PEFT linear layers were found for the detail LoRA")

    branch_records = {}
    for name, module in candidates:
        base = module.base_layer
        branch = ERPBranchLoRA(
            base.in_features,
            base.out_features,
            detail_rank,
            alpha,
            dropout,
            use_local=True,
        )
        module.add_module("erp_detail", branch)
        branch_records[name] = branch

    transformer._erp_detail_enabled = True
    transformer._erp_tau = tau
    transformer._erp_hook_handles = []

    for name, module in candidates:
        branch = branch_records[name]

        def make_detail_hook(branch_module):
            def detail_hook(_module, inputs, output):
                x = inputs[0]
                h = getattr(transformer, "_erp_token_height", None)
                w = getattr(transformer, "_erp_token_width", None)
                text_len = int(getattr(transformer, "_erp_text_length", 0))
                bounds = _image_token_slice(x, h, w, text_len)
                if bounds is None:
                    return output
                start, end = bounds
                if output.ndim != 3 or output.shape[0] != x.shape[0] or output.shape[1] < end:
                    raise RuntimeError(
                        f"ERP detail output {tuple(output.shape)} cannot take image tokens [{start}:{end}] from {tuple(x.shape)}"
                    )
                delta = branch_module(x[:, start:end], h, w)
                full = torch.zeros_like(output)
                full[:, start:end] = delta.to(dtype=full.dtype)
                gate = getattr(transformer, "_erp_gate_detail", None)
                if gate is None:
                    raise RuntimeError("ERP detail gate is missing on the hooked transformer")
                return output + gate.to(dtype=output.dtype, device=output.device) * full

            return detail_hook

        transformer._erp_hook_handles.append(module.register_forward_hook(make_detail_hook(branch)))

    return {
        "version": "detail_v1",
        "detail_rank": detail_rank,
        "alpha": alpha,
        "dropout": dropout,
        "tau": tau,
        "gate": "exp_quadratic",
        "detail_target_count": len(candidates),
        "detail_targets": [name for name, _ in candidates],
        "local_kernel": "depthwise_3x3_rank_space",
    }


def freeze_erp_branches(transformer: nn.Module) -> int:
    frozen = 0
    for name, parameter in transformer.named_parameters():
        if ".erp_detail." in name:
            parameter.requires_grad_(False)
            frozen += 1
    return frozen
