"""Regression cases for projection, scoring and aggregation protocols."""

import base64
import hashlib
import io
from unittest.mock import patch

import numpy as np
import pytest
from panobench.evaluate import Evaluator, run
from panobench.inputs import Images
from panobench.metrics import qa
from panobench.metrics.statistics import diversity
from panobench.projection import CAMERAS, Camera, Projector
from panobench.protocol import SEEDS, alignment_batches, select
from panobench.report import paper_table, read_run, summarize
from PIL import Image


@pytest.mark.parametrize(
    "width, expected",
    [
        (2048, "8af0717c7c2ec05a850443b79dcafe809967700db60b3f862ef44e88ce4685ee"),
        (4096, "501f1b9e7df443b28534fcbca79c5f42dc4b25cfcd8f523256e82e4e0f8c5782"),
    ],
)
def test_reference_pixels(width, expected, monkeypatch):
    # Synthetic image with texture on both sides of the seam. Goldens come from
    # the original CPU renderer using a small canvas so no GPU is needed in CI.
    rgb = np.random.default_rng(13).integers(0, 256, (width // 2, width, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    monkeypatch.setitem(CAMERAS, "tiny", Camera((16, 9), 120, ((177, 17),)))
    (view,) = Projector("tiny")(image)
    assert hashlib.sha256(view.tobytes()).hexdigest() == expected
    if width == 4096:
        card, group = next(qa.batches(select("qa")[0]))
        url = qa.messages(card, group, image)[1]["content"][1]["image_url"]["url"]
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as canvas:
            assert canvas.size == (2048, 1024)
            assert hashlib.sha256(canvas.tobytes()).hexdigest() == (
                "69eb30ca7d5b7d0a9963abd4245f0be493f50f8edac22ea6c167855ed33b08a9"
            )


@pytest.mark.parametrize(
    "task, width, expected",
    [
        ("hps", 1024, "62f661e886c4523c4c6ea2fe0baf43a84f89a0da598bfc54404b2a37c1904435"),
        ("qalign", 1920, "f22d6d558a34622322925c3ab2fc423f76e5b765bebac121f40e976c996631c9"),
        ("realign", 2048, "0ecbe1974d1595d776f01f6294a4e81c3e5eb5d92d4eee8080b4abcd6baa23a7"),
        ("realign", 4096, "7a11604c74bd5e4a0ce27aa460aad4b420011f70fe3acfbbad655524dea0aa94"),
    ],
)
def test_quality_and_aesthetics_project_before_resizing(task, width, expected, monkeypatch):
    # Original renderer with a W/4 square RGB8 cut, then one Lanczos resize to 576.
    rgb = np.random.default_rng(13).integers(0, 256, (width // 2, width, 3), dtype=np.uint8)
    name = "horizon8" if task == "hps" else "random20"
    camera = CAMERAS[name]
    assert camera.hfov == 90
    monkeypatch.setitem(CAMERAS, name, Camera(camera.size, camera.hfov, ((177, 17),)))
    (view,) = Evaluator(task, "cpu").project(Image.fromarray(rgb))
    assert view.size == (576, 576)
    assert hashlib.sha256(view.tobytes()).hexdigest() == expected


@pytest.mark.parametrize("task", ["realign", "qalign", "hps"])
def test_quality_grid_tracks_each_native_width(task):
    project = Evaluator(task, "cpu").project
    for width, side in [(1024, 256), (1920, 480), (2048, 512), (4096, 1024)]:
        assert project.render_size(width) == (side, side)


@pytest.mark.parametrize("task", ["dino", "is", "fid", "style"])
def test_other_metrics_keep_fixed_sampling_grids(task):
    project = Evaluator(task, "cpu").project
    expected = (2048, 1152) if task == "style" else (1152, 1152)
    assert project.render_size(2048) == project.render_size(4096) == expected


def test_fid_reference_always_uses_canonical_grid(tmp_path):
    paths = [tmp_path / f"{k}.png" for k in ("generated", "reference")]
    for path in paths:
        Image.new("RGB", (4096, 2048)).save(path)
    sizes = []
    evaluator = Evaluator("fid", "cpu")
    evaluator.project = lambda image: sizes.append(image.size)
    evaluator.net = lambda views: np.ones((8, 2048))
    evaluator.score(select("fid")[0], paths, [], tmp_path)
    assert sizes == [(4096, 2048), (2048, 1024)]


def test_alignment_mixed_seed_batch_resume(tmp_path, monkeypatch):
    first = alignment_batches(True)[0]
    assert [seed for _, seed in first] == [123] * 5 + [3407, 3407, 123]
    prompts = [p for p in select("alignment") if p.id in dict(first)]
    source, result = Images(tmp_path), tmp_path / "report"
    image = Image.new("RGB", (4096, 2048))
    image.save(tmp_path / "input.png")
    for p in prompts:
        for seed in SEEDS:
            path = source.path(p, seed)
            path.parent.mkdir(exist_ok=True)
            path.hardlink_to(tmp_path / "input.png")
    calls = []
    values = {p.text: i / 10 for i, p in enumerate(prompts)}

    def encode(images, texts):
        calls.append(texts)
        return [values[t] for t in texts]

    monkeypatch.setattr(Evaluator, "load", lambda self: setattr(self, "net", encode))
    with patch("panobench.evaluate.load_erp", return_value=image):
        run("alignment", source, prompts, result)
        assert calls[0] == [next(p.text for p in prompts if p.id == pid) for pid, _ in first]
        meta, rows = read_run(result, "alignment")
        assert meta["batch_schedule"] == "native_4k"
        for p in prompts:
            assert rows[p.id]["scores"]["qwen_t_erp"] == values[p.text]
        calls.clear()
        run("alignment", source, prompts, result)
        assert not calls
        path = source.path(next(p for p in prompts if p.id == first[0][0]), first[0][1])
        path.unlink()
        Image.new("RGB", image.size, "blue").save(path)
        run("alignment", source, prompts, result)
        assert len(calls) == 1 and len(calls[0]) == 8


def test_paper_summary_shows_one_vqa_score():
    rows = [
        {
            "task": "qa",
            "scope": "fine_grained_qa",
            "metric": "item_accuracy",
            "estimate": 503 / 543,
        },
        {"task": "alignment", "scope": "style", "metric": "qwen_t_erp", "estimate": 0.75},
    ]
    table = "\n".join(paper_table(rows))
    assert table.count("VQA") == 1
    assert "| VQA ↑ | 92.63% |" in table
    assert "0.7500" not in table


def test_qa_facet_bootstrap_preserves_empty_clusters():
    questions = qa.questions()
    data = {}
    count = []
    for i, (pid, items) in enumerate(questions.items()):
        data[pid] = {
            "status": "complete",
            "questions": [dict(q, correct=i % 3 == 0, uncertain=False) for q in items],
        }
        count.append(sum(q["card"] == "A4" for q in items))
    row = next(
        r
        for r in summarize("qa", {}, data)
        if r["scope"].endswith("/A4") and r["metric"] == "item_accuracy"
    )
    ix = np.random.default_rng(20261023).integers(0, 185, (10000, 185))
    n = np.array(count)[ix]
    boot = (n * (ix % 3 == 0)).sum(axis=1) / n.sum(axis=1)
    np.testing.assert_allclose(row["ci95"], np.quantile(boot, [0.025, 0.975]))


def test_zero_dino_view_is_invalid():
    features = np.ones((4, 20, 3))
    features[0, 0] = 0
    with pytest.raises(ValueError, match="Zero DINO view"):
        diversity(features)
