"""Join native Panova outputs or external generation manifests to public jobs."""

from pathlib import Path

from PIL import Image

from .io_utils import read_jsonl
from .protocol import QUALITY, catalog


def load_erp(path: Path) -> Image.Image:
    with Image.open(path) as image:
        if (
            image.width != 2 * image.height
            or getattr(image, "n_frames", 1) != 1
            or image.getexif().get(274, 1) != 1
        ):
            raise ValueError(f"Expected a single upright 2:1 panorama: {path}")
        return image.convert("RGB")


class Images:
    def __init__(self, root=None, manifests=()):
        self.root = root
        self.paths = {}
        self.model_id = None
        if root is not None:
            return
        by_id = {p.id: p for p in catalog()}
        by_text = {p.text: p for p in catalog()}
        models = set()
        for manifest in manifests:
            for row in read_jsonl(manifest):
                # Older Panova manifests use different IDs. Resolve those by exact caption.
                p = by_id.get(row.get("prompt_id")) or by_text.get(row.get("prompt"))
                if not p or row.get("prompt", p.text) != p.text:
                    raise ValueError(
                        f"Unknown prompt or caption mismatch in {manifest}: {row.get('prompt_id')}"
                    )
                seed = row["seed"]
                if type(seed) is not int or seed not in p.seeds():
                    raise ValueError(f"Invalid seed {seed} for {p.id}")
                key = p.id, seed
                if key in self.paths:
                    raise ValueError(f"Duplicate sample {key}")
                if row.get("model_id"):
                    models.add(row["model_id"])
                # Some manifests store a resized comparison copy alongside the original.
                source = row["image_path"]
                if p.split == QUALITY:
                    source = row.get("native_image_path") or source
                self.paths[key] = manifest.parent / source
        if len(models) > 1:
            raise ValueError("Provide one model per run")
        self.model_id = next(iter(models), None)

    def path(self, prompt, seed):
        if self.root is not None:
            return self.root / prompt.id / f"seed_{seed}.png"
        key = prompt.id, seed
        if key not in self.paths:
            raise FileNotFoundError(f"Missing manifest entry: {key}")
        return self.paths[key]
