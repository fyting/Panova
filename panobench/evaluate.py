"""Checkpoint complete prompt groups. No learned metric is loaded at import time."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from PIL import Image

from .inputs import load_erp
from .io_utils import DATA, ROOT, sha256, write_json, write_jsonl
from .metrics import qa
from .metrics.seam import seam
from .metrics.statistics import diversity, frechet, panorama_is
from .metrics.weights import MODELS
from .projection import NATIVE, Projector, canonical
from .protocol import QUALITY, TASKS, Prompt, alignment_batches, references


def backend(task, device):
    if task == "alignment":
        from .metrics.alignment import Alignment

        return Alignment(device)
    if task == "style":
        from .metrics.style import Style

        return Style(device)
    if task in ("realign", "qalign"):
        from .metrics.quality import QAlign, ReAlign

        return (ReAlign if task == "realign" else QAlign)(device)
    if task == "hps":
        from .metrics.aesthetics import Aesthetics

        return Aesthetics(device)
    if task in ("dino", "is", "fid"):
        from .metrics.features import Features

        return Features(task, device)
    raise ValueError(f"Unknown model: {task}")


def provenance(task, answers):
    digest = hashlib.sha256()
    for folder in (ROOT, ROOT / "metrics"):
        for path in sorted(folder.glob("*.py")):
            digest.update(path.read_bytes())
    versions = {}
    for pkg in (
        "numpy",
        "Pillow",
        "torch",
        "torchvision",
        "triton",
        "qwen-vl-utils",
        "accelerate",
        "transformers",
        "pytorch-fid",
        "fla-core",
        "ms-swift",
    ):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    info = {
        "task": task,
        "code_sha256": digest.hexdigest(),
        "data_sha256": sha256(DATA / "checksums.json"),
        "camera": TASKS[task].camera,
        "versions": versions,
    }
    if task in MODELS:
        info["weights"] = MODELS[task]
    if task == "hps":
        info.update(base=MODELS["hps_base"], text="", iter_step=0)
    if task == "qa":
        info["answers_sha256"] = sha256(answers)
    return info


class Evaluator:
    def __init__(self, task, device, answers=None):
        self.task = task
        self.device = device
        self.net = self.project = None
        spec = TASKS[task]
        if spec.camera != "erp":
            self.project = Projector(spec.camera, device, native_views=QUALITY in spec.splits)
        self.answers = qa.load_answers(answers) if task == "qa" else None

    def load(self):
        if self.net is not None or self.task in ("seam", "qa"):
            return
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.net = backend(self.task, self.device)

    def score(self, prompt, paths, hashes, folder):
        task = self.task
        if task == "qa":
            load_erp(paths[0])
            return {"questions": qa.grade(prompt, hashes[0], self.answers)}
        scores, features = [], []
        for index, path in enumerate(paths):
            image = load_erp(path)
            if task == "fid" and index == 1:
                image = canonical(image)
            if task == "seam":
                scores.append(seam(image))
            elif task == "style":
                scores.append(self.net(self.project(image), prompt))
            elif task in ("realign", "qalign", "hps"):
                values = [self.net(v) for v in self.project(image)]
                expected = 8 if task == "hps" else 20
                if len(values) != expected or not np.isfinite(values).all():
                    raise ValueError(f"Expected {expected} finite scores")
                scores.append({TASKS[task].outputs[0]: float(np.mean(values)), "views": values})
            else:
                features.append(self.net(self.project(image)))
        if features:
            array = np.stack(features)
            target = folder / f"{prompt.id}.npy"
            if task == "fid":
                if array.shape != (2, 8, 2048) or not np.isfinite(array).all():
                    raise ValueError("Expected generated and reference pool3 features")
                metrics = {}
            else:
                reduce = diversity if task == "dino" else panorama_is
                metrics = {TASKS[task].outputs[0]: reduce(array)}
            np.save(target, array)
            return {"scores": metrics, "features_sha256": sha256(target)}
        metrics = {k: float(np.mean([s[k] for s in scores])) for k in TASKS[task].outputs}
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError("Non-finite scores")
        return {"scores": metrics, "samples": scores}


@dataclass
class Sample:
    prompt: Prompt
    paths: list[Path]
    hashes: list[str]
    task: str

    def record(self):
        seeds = self.prompt.seeds(self.task)
        row = {
            "prompt_id": self.prompt.id,
            "split": self.prompt.split,
            "seeds": list(seeds),
            "image_sha256": self.hashes[: len(seeds)],
        }
        if self.task == "fid":
            row["reference_sha256"] = self.hashes[-1]
        return row


def score_one(evaluator, sample, cache, fingerprint):
    key = [fingerprint, *sample.hashes]
    cached = cached_result(cache, sample.prompt, key)
    if cached:
        return cached
    evaluator.load()
    try:
        detail = evaluator.score(sample.prompt, sample.paths, sample.hashes, cache)
    except (ValueError, OSError) as e:
        return {**sample.record(), "status": "invalid", "error": str(e)}
    row = {**sample.record(), "status": "complete", **detail}
    write_json(cache / f"{sample.prompt.id}.json", {"key": key, "row": row})
    return row


def score_alignment(evaluator, samples, cache, fingerprint, info):
    """Cache whole batches because padding affects BF16 scores. Regroup all four seeds last."""
    jobs = {}
    results = {}
    native = None
    for sample in samples:
        p = sample.prompt
        try:
            if native is None:
                with Image.open(sample.paths[0]) as first:
                    native = first.size == NATIVE
        except OSError as e:
            results[p.id] = {**sample.record(), "status": "invalid", "error": str(e)}
            continue
        for i, seed in enumerate(p.seeds()):
            jobs[p.id, seed] = (p.text, sample.paths[i], sample.hashes[i])

    info["batch_schedule"] = "native_4k" if native else "canonical"
    scores = {}
    for number, batch in enumerate(alignment_batches(native)):
        selected = [job for job in batch if job in jobs]
        if not selected:
            continue
        key = [fingerprint, *[[pid, seed, jobs[pid, seed][2]] for pid, seed in selected]]
        path = cache / f"batch_{number:04d}.json"
        saved = json.loads(path.read_text()) if path.is_file() else {}
        if saved.get("key") == key:
            values = saved["scores"]
        else:
            evaluator.load()
            try:
                images = [load_erp(jobs[j][1]) for j in selected]
                if any((im.size == NATIVE) != native for im in images):
                    raise ValueError("Use one generation resolution per alignment run")
                values = evaluator.net(images, [jobs[j][0] for j in selected])
                if len(values) != len(selected) or not np.isfinite(values).all():
                    raise ValueError("Invalid alignment scores")
            except (ValueError, OSError) as e:
                for pid, _ in selected:
                    results[pid] = {"status": "invalid", "error": str(e)}
                continue
            write_json(path, {"key": key, "scores": values})
        scores.update(zip(selected, values, strict=True))
        if number % 10 == 0:
            print(f"alignment  {len(scores)}/{len(jobs)} images", flush=True)
    for sample in samples:
        pid = sample.prompt.id
        if pid in results:
            yield {**sample.record(), **results[pid]}
            continue
        values = [scores[pid, seed] for seed in sample.prompt.seeds()]
        yield {
            **sample.record(),
            "status": "complete",
            "scores": {"qwen_t_erp": float(np.mean(values))},
            "samples": [{"qwen_t_erp": v} for v in values],
        }


def cached_result(folder, prompt, key):
    path = folder / f"{prompt.id}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["key"] == key:
            row = record["row"]
            if "features_sha256" in row:
                features = path.with_suffix(".npy")
                if not features.is_file() or sha256(features) != row["features_sha256"]:
                    return None
            return row
    return None


def run(
    task, images, prompts, out, *, device="cuda:0", references_dir=None, answers=None, workers=1
):
    if workers != 1 and task != "seam":
        raise ValueError("--workers is available for CPU seam scoring only")
    if task == "fid" and not references_dir:
        raise ValueError("Horizon8-FID needs --references with the full Matterport3D ERPs")
    if task == "qa" and not answers:
        raise ValueError("Provide reviewed --answers or use the judge command first")
    evaluator = Evaluator(task, device, answers)
    info = provenance(task, answers)
    info.update(model_id=images.model_id, device="cpu" if task in ("seam", "qa") else device)
    if info["device"].startswith("cuda") and "torch" in info["versions"]:
        import torch

        if torch.cuda.is_available():
            info["runtime"] = {
                "gpu": torch.cuda.get_device_name(device),
                "capability": torch.cuda.get_device_capability(device),
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
            }
    if task == "qa":
        info["judge"] = next(iter(evaluator.answers.values()))["model"]
    fingerprint = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    directory = out / task
    cache = directory / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    meta = directory / "run.json"
    ids = [p.id for p in prompts]
    if meta.exists() and not set(json.loads(meta.read_text())["prompts"]) <= set(ids):
        raise ValueError("This run covers other prompts. Use a separate output for the subset.")
    info.update(prompts=ids, status="running")
    write_json(meta, info)
    records = {}

    def collect():
        for p in prompts:
            seeds = p.seeds(task)
            try:
                paths = [images.path(p, s) for s in seeds]
                if task == "fid":
                    paths.append(references_dir / references()[p.number - 1])
                yield Sample(p, paths, [sha256(path) for path in paths], task)
            except (FileNotFoundError, IsADirectoryError) as e:
                records[p.id] = {
                    "prompt_id": p.id,
                    "split": p.split,
                    "seeds": list(seeds),
                    "status": "missing",
                    "error": str(e),
                }

    def process(sample):
        return score_one(evaluator, sample, cache, fingerprint)

    if task == "alignment":
        for row in score_alignment(evaluator, list(collect()), cache, fingerprint, info):
            records[row["prompt_id"]] = row
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            stream = pool.map(process, collect()) if workers > 1 else map(process, collect())
            for i, row in enumerate(stream, 1):
                records[row["prompt_id"]] = row
                if i == 1 or i % 10 == 0 or i == len(prompts):
                    print(f"{task}  {len(records)}/{len(prompts)} prompts", flush=True)
    rows = [records[p.id] for p in prompts]
    for row in [r for r in rows if "error" in r][:10]:
        print(f"{row['prompt_id']}: {row['error']}", file=sys.stderr)
    valid = sum(row["status"] == "complete" for row in rows)
    if task == "fid" and valid == len(rows):
        pairs = np.stack([np.load(cache / f"{p.id}.npy", allow_pickle=False) for p in prompts])
        info["horizon8_fid"] = frechet(pairs[:, 0], pairs[:, 1])
    results = directory / "results.jsonl"
    write_jsonl(results, rows)
    info.update(
        valid=valid,
        status="complete" if valid == len(prompts) else "incomplete",
        results_sha256=sha256(results),
    )
    write_json(meta, info)
    return info
