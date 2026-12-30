"""Pinned evaluator assets. Local overrides point at unpacked snapshots."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from ..io_utils import DATA, sha256

MODELS = json.loads((DATA / "models.json").read_text())


def verify(path, expected):
    if sha256(Path(path)) != expected:
        raise ValueError(f"Unexpected file digest: {path}")


def snapshot(name):
    spec = MODELS[name]
    custom = os.getenv("PANOBENCH_" + name.upper())
    if custom:
        path = Path(custom).expanduser()
    else:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(spec["files"]) if name == "hps" else None,
            )
        )
    for filename, digest in spec.get("files", {}).items():
        verify(path / filename, digest)
    return path


def torch_weights(name, url):
    import torch

    spec = MODELS[name]
    path = Path(torch.hub.get_dir()) / "checkpoints" / spec["filename"]
    if not path.exists():
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as scratch:
            temp = Path(scratch) / path.name
            urlretrieve(url, temp)
            verify(temp, spec["sha256"])
            temp.replace(path)
    verify(path, spec["sha256"])
    return path
