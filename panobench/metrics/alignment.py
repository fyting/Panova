"""Independent full-panorama and text embeddings via the pinned Qwen wrapper."""

import importlib.util
import sys

import torch

from ..projection import canonical
from .weights import snapshot


class Alignment:
    def __init__(self, device):
        path = snapshot("alignment")
        spec = importlib.util.spec_from_file_location(
            "qwen_embedding", path / "scripts/qwen3_vl_embedding.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.instruction = "Represent the user's input."
        with torch.cuda.device(device):
            self.encoder = module.Qwen3VLEmbedder(
                model_name_or_path=str(path),
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                max_pixels=1843200,
                max_length=8192,
                default_instruction=self.instruction,
            )
        self.encoder.model.config.use_cache = False
        # Reject the official wrapper's NULL fallback and silently truncated texts.
        original = self.encoder._preprocess_inputs

        def checked(conversations):
            proc = self.encoder.processor
            rendered = proc.apply_chat_template(
                conversations, add_generation_prompt=True, tokenize=False
            )

            tokens = proc.tokenizer(rendered, truncation=False, padding=False)["input_ids"]
            counts = [
                sum(c["type"] == "image" for turn in conv for c in turn["content"])
                for conv in conversations
            ]
            lengths = [len(t) + 1799 * n for t, n in zip(tokens, counts)]
            if max(lengths) > 8192:
                raise ValueError("Qwen input too long")
            data = original(conversations)
            if data["attention_mask"].sum(-1).tolist() != lengths:
                raise ValueError("Qwen input truncated or unreadable")
            if sum(counts) and data["image_grid_thw"].tolist() != [[1, 60, 120]] * sum(counts):
                raise ValueError("Expected 1920×960 Qwen images")
            return data

        self.encoder._preprocess_inputs = checked

    def encode(self, items):
        inputs = [dict(item, instruction=self.instruction) for item in items]
        raw = self.encoder.process(inputs, normalize=False).float()
        norms = raw.norm(dim=-1, keepdim=True)
        if raw.shape != (len(items), 2048) or not torch.isfinite(raw).all() or (norms <= 0).any():
            raise ValueError("Invalid Qwen embedding")
        return raw / norms

    @torch.inference_mode()
    def __call__(self, images, texts):
        text = self.encode([{"text": t} for t in texts])
        visual = self.encode([{"image": canonical(image)} for image in images])
        return (visual * text).sum(-1).tolist()
