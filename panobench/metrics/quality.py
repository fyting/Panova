"""Random20 image quality. Run each model in its own Transformers environment."""

import importlib
import json

import numpy as np
import torch

from ..io_utils import DATA
from .weights import snapshot


def freeze_kernels():
    """Match the reference BF16 reductions instead of timing-dependent autotuning."""
    for name, spec in json.loads((DATA / "kernels.json").read_text()).items():
        module, attribute = name.rsplit(".", 1)
        kernel = getattr(importlib.import_module(module), attribute)
        while not hasattr(kernel, "configs"):
            kernel = kernel.fn
        matches = [
            cfg for cfg in kernel.configs if all(getattr(cfg, k) == v for k, v in spec.items())
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing frozen FLA kernel for {name}. Use fla-core==0.4.1")
        kernel.configs = matches
        kernel.cache.clear()


class ReAlign:
    def __init__(self, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.set_num_threads(1)
        path = str(snapshot("realign"))
        self.device = device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            )
            .eval()
            .to(device)
        )
        module = importlib.import_module(type(self.model).__module__)
        if not getattr(module, "chunk_gated_delta_rule", None) or getattr(
            module, "causal_conv1d_fn", None
        ):
            raise ValueError("Q-ReAlign-Lite requires FLA with native Torch convolution")
        freeze_kernels()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Can you rate the quality of this picture?"},
                ],
            }
        ]
        template = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        self.text = template + "The quality of the image is"
        self.levels = torch.tensor([8800, 1603, 6415, 7604, 3743], device=device)
        self.weights = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], device=device)

    @torch.inference_mode()
    def __call__(self, view):
        inputs = self.processor(
            text=[self.text], images=[view], return_tensors="pt", padding=True
        ).to(self.device)
        if (
            inputs["image_grid_thw"].tolist() != [[1, 36, 36]]
            or inputs["input_ids"].shape != (1, 351)
            or inputs["attention_mask"].sum(-1).tolist() != [351]
        ):
            raise ValueError("Unexpected Q-ReAlign-Lite image grid or text length")
        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, self.levels]
        return float((logits.float().softmax(-1) * self.weights).sum(-1).item())


class QAlign:
    def __init__(self, device):
        from pyiqa.archs.q_align.modeling_mplug_owl2 import MPLUGOwl2LlamaForCausalLM

        self.device = device
        torch.set_num_threads(1)
        self.model = MPLUGOwl2LlamaForCausalLM.from_pretrained(
            str(snapshot("qalign")),
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map={"": device},
            local_files_only=True,
        ).eval()

    @torch.inference_mode()
    def __call__(self, view):
        from torchvision.transforms.functional import to_pil_image

        # Reproduce PyIQA’s RGB float tensor → PIL conversion before OneAlign.
        rgb = np.asarray(view, dtype=np.float32) / 255.0
        image = to_pil_image(torch.from_numpy(rgb).permute(2, 0, 1).to(self.device))
        pixels = self.model.image_processor.preprocess(image, return_tensors="pt")["pixel_values"]
        tensor = pixels.to(self.device, dtype=torch.float16)
        return float(
            self.model.score(
                images=None, image_tensor=tensor, task_="quality", input_="image"
            ).item()
        )
