"""Distill LoRA target modules for Panova-8step-opd inference."""
from __future__ import annotations


def default_distill_targets() -> list[str]:
    """Match DiffSynth FLUX.2 OPD LoRA targets, extended to this 9B's 24 single blocks."""
    return [
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "add_q_proj",
        "add_k_proj",
        "add_v_proj",
        "to_add_out",
        "linear_in",
        "linear_out",
        "to_qkv_mlp_proj",
    ] + [f"single_transformer_blocks.{index}.attn.to_out" for index in range(24)]


def default_lora_targets() -> list[str]:
    """Base Panova / in-out LoRA targets (FLUX.2 Klein Diffusers)."""
    return ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"] + [
        f"single_transformer_blocks.{index}.attn.to_out" for index in range(24)
    ]
