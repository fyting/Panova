"""Single source of truth for the released sets, seed schedule and metric scopes."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

from .io_utils import DATA, ROOT, read_jsonl

SEEDS = (42, 123, 2024, 3407)
GENERAL = "general_scene"
STYLE = "style"
QUALITY = "dedicated_quality_aesthetics"
SHORT = "short"
REFERENCE = "real_world_reference"
QA = "fine_grained_qa"
COUNTS = {GENERAL: 473, STYLE: 311, QUALITY: 100, SHORT: 100, REFERENCE: 1092, QA: 185}


@dataclass(frozen=True)
class Task:
    splits: tuple[str, ...]
    outputs: tuple[str, ...]
    camera: str = "erp"
    single_seed: bool = False


TASKS = {
    "seam": Task((GENERAL, STYLE), ("cyclic_ds", "rgb_l1")),
    "alignment": Task((GENERAL, STYLE), ("qwen_t_erp",)),
    "style": Task((STYLE,), ("style_control", "compliance"), "horizon4", True),
    "realign": Task((QUALITY,), ("q_realign_lite",), "random20"),
    "qalign": Task((QUALITY,), ("q_align",), "random20"),
    "hps": Task((QUALITY,), ("hpsv3pp",), "horizon8"),
    "dino": Task((SHORT,), ("dino_distance",), "random20"),
    "is": Task((SHORT,), ("panorama_is",), "random20"),
    "fid": Task((REFERENCE,), ("horizon8_fid",), "horizon8", True),
    "qa": Task((QA,), ("item_accuracy", "uncertain_rate"), single_seed=True),
}


@dataclass(frozen=True)
class Prompt:
    split: str
    number: int
    text: str

    @property
    def id(self):
        return f"{self.split}_{self.number:04d}"

    def seeds(self, task=None):
        if self.split in (REFERENCE, QA) or (task and TASKS[task].single_seed):
            return (42,)
        return SEEDS

    def jobs(self, task=None):
        for seed in self.seeds(task):
            yield {"prompt_id": self.id, "prompt": self.text, "seed": seed}


@lru_cache(maxsize=1)
def catalog():
    """Check prompt order as well as content before joining any sidecar by row."""
    files = json.loads((DATA / "checksums.json").read_text())
    for name, expected in files.items():
        contents = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f"Panobench data changed: {name}")
    prompts = []
    for split, size in COUNTS.items():
        rows = list(read_jsonl(ROOT / "prompts" / f"{split}.jsonl"))
        if len(rows) != size:
            raise ValueError(f"Expected {size} prompts for {split}")
        prompts.extend(Prompt(split, i, r["caption"]) for i, r in enumerate(rows, 1))
    return tuple(prompts)


def select(task=None, splits=None, limit=None):
    scope = TASKS[task].splits if task else tuple(COUNTS)
    if splits and not set(splits) <= set(scope):
        raise ValueError(f"{task} accepts only {', '.join(scope)}")
    return [
        p
        for p in catalog()
        if p.split in (splits or scope) and (limit is None or p.number <= limit)
    ]


@lru_cache(maxsize=1)
def styles():
    return json.loads((DATA / "styles.json").read_text())


def style_group(prompt):
    return styles()["groups"][prompt.number - 1]


@lru_cache(maxsize=1)
def references():
    return (DATA / "matterport3d.txt").read_text().splitlines()


def alignment_batches(native):
    """Return the eight-image padding groups in the reference inference order."""
    if native:
        # The indices enumerate all alignment jobs in prompt-major, seed-minor order.
        jobs = [(p.id, seed) for p in select("alignment") for seed in SEEDS]
        indices = json.loads((DATA / "alignment_4k.json").read_text())
        return [[jobs[i] for i in batch] for batch in indices]
    groups = json.loads((DATA / "alignment_batches.json").read_text())
    return [[(pid, seed) for pid in group] for group in groups for seed in SEEDS]
