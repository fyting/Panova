"""Load Detailer student checkpoint (ema or raw)."""
from __future__ import annotations

from pathlib import Path


def load_student(checkpoint: Path, weights: str = "ema", device=None):
    import torch

    from panova.detailer_8k.student import FluxStudentTransformer, model_config_of

    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    student = FluxStudentTransformer(model_config_of(ckpt))
    if weights == "raw":
        state = dict(ckpt["model"])
    else:
        names = [name for name, _ in student.named_parameters()]
        state = dict(ckpt["model"])
        state.update(dict(zip(names, ckpt["ema"], strict=True)))
    missing, unexpected = student.load_state_dict(state, strict=True)
    del ckpt, state
    student.eval().requires_grad_(False)
    student.to(device=device, dtype=torch.bfloat16)
    print(
        f"loaded Detailer student weights={weights} missing={missing} unexpected={unexpected}",
        flush=True,
    )
    return student
