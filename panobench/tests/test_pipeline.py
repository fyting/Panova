import json
from unittest.mock import patch

import numpy as np
import pytest
from panobench.cli import execute, parse_args
from panobench.evaluate import run
from panobench.inputs import Images
from panobench.io_utils import read_jsonl, sha256, write_jsonl
from panobench.metrics import qa
from panobench.protocol import GENERAL, select
from panobench.report import read_run, report, summarize
from PIL import Image


def cli(*args):
    return execute(parse_args([str(a) for a in args]))


def generate(folder, prompts):
    for p in prompts:
        for seed in p.seeds():
            path = Images(folder).path(p, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 32), (seed % 256, 1, 2)).save(path)


def test_cli_resume_and_incomplete_scope(tmp_path):
    out = tmp_path / "run"
    images = tmp_path / "images"
    jobs = tmp_path / "jobs.jsonl"
    assert cli("jobs", "--task", "seam", "--limit", 1, "--out", jobs) == 0
    prompts = select("seam", limit=1)
    assert list(read_jsonl(jobs)) == [job for p in prompts for job in p.jobs()]
    generate(images, prompts)
    opts = ("--images", images, "--limit", 1)
    assert cli("check", "--task", "seam", *opts) == 0

    def score():
        return cli("score", "seam", *opts, "--out", out)

    assert score() == 0
    info, rows = read_run(out, "seam")
    assert info["valid"] == 2
    assert rows[prompts[0].id]["scores"]["cyclic_ds"] == 0
    with patch("panobench.evaluate.seam", side_effect=AssertionError):
        assert score() == 0
    assert report(out)["results"][0]["estimate"] is None
    path = Images(images).path(prompts[0], 123)
    Image.new("RGB", (21, 21)).save(path)
    assert score() == 1
    assert read_run(out, "seam")[1][prompts[0].id]["status"] == "invalid"
    path.unlink()
    assert cli("check", "--task", "seam", *opts) == 1
    assert score() == 1
    assert read_run(out, "seam")[1][prompts[0].id]["status"] == "missing"
    (out / "seam" / "results.jsonl").write_text("")
    with pytest.raises(ValueError, match="Changed"):
        report(out)


def test_qa_blinding_replay_and_uncertainty(tmp_path):
    prompts = select("qa", limit=1)
    p = prompts[0]
    generate(tmp_path, prompts)
    images = Images(tmp_path)
    out = tmp_path / "judge"
    path = images.path(p, 42)
    rows = []
    for card, batch in qa.batches(p):
        packet = json.dumps(qa.messages(card, batch, Image.new("RGB", (64, 32))))
        assert p.text[:40] not in packet
        assert all(k not in packet for k in ("correct_choice_id", "question_id", p.id))
        answer = {"number": 1, "choice": "U", "reason": "Obscured"}
        response = {
            "input_readable": True,
            "answers": [dict(answer, number=i + 1) for i in range(len(batch))],
        }
        rows.extend(
            dict(a, image_sha256=sha256(path), model="test") for a in qa.decode(batch, response)
        )
        response["answers"].append(answer)
        with pytest.raises(ValueError):
            qa.decode(batch, response)
    with patch("panobench.metrics.qa.urlopen", side_effect=AssertionError):
        qa.judge(images, prompts, out, "test", None)
    answers = tmp_path / "review.jsonl"
    write_jsonl(answers, rows)
    assert run("qa", images, prompts, out, answers=answers)["valid"] == 1
    result = read_run(out, "qa")[1][p.id]["questions"]
    assert all(r["uncertain"] and not r["correct"] for r in result)
    write_jsonl(answers, rows + [rows[0]])
    with pytest.raises(ValueError):
        qa.load_answers(answers)


def test_report_is_prompt_weighted_and_paired():
    rows = {
        p.id: {"status": "complete", "scores": {"qwen_t_erp": float(p.split == GENERAL)}}
        for p in select("alignment")
    }
    overall = next(summarize("alignment", {}, rows, ({}, rows)))
    assert overall["estimate"] == pytest.approx(473 / 784)
    assert overall["delta"] == 0 and overall["delta_ci95"] == [0, 0]
    rows.pop(next(iter(rows)))
    assert next(summarize("alignment", {}, rows))["estimate"] is None


def test_qa_weights_each_question_equally():
    groups = qa.questions()
    rows = {
        k: {
            "status": "complete",
            "questions": [dict(q, correct=len(qs) > 2, uncertain=len(qs) <= 2) for q in qs],
        }
        for k, qs in groups.items()
    }
    baseline = {
        k: {
            "status": "complete",
            "questions": [dict(q, correct=i == 0, uncertain=False) for i, q in enumerate(qs)],
        }
        for k, qs in groups.items()
    }
    summary = {
        r["metric"]: r
        for r in summarize("qa", {}, rows, other=({}, baseline))
        if r["scope"] == "fine_grained_qa"
    }
    lengths = np.array(list(map(len, groups.values())))
    assert set(summary) == {"item_accuracy", "uncertain_rate"}
    assert all(r["questions"] == 543 for r in summary.values())
    correct = lengths[lengths > 2].sum()
    assert summary["item_accuracy"]["estimate"] == pytest.approx(correct / 543)
    assert summary["item_accuracy"]["delta"] == pytest.approx((correct - len(groups)) / 543)
    assert summary["uncertain_rate"]["estimate"] == pytest.approx(lengths[lengths <= 2].sum() / 543)


def test_judge_budget_blind_requests_and_resume(tmp_path, monkeypatch):
    import io

    prompts = select("qa", limit=2)
    generate(tmp_path, prompts)
    images = Images(tmp_path)
    out = tmp_path / "qa"
    monkeypatch.setenv("PANOBENCH_QA_URL", "https://example.invalid/chat/completions")
    monkeypatch.setenv("PANOBENCH_QA_KEY", "local-test")
    expected = [batch for p in prompts for card, batch in qa.batches(p)]
    calls = []

    def endpoint(request, timeout):
        batch = expected[len(calls)]
        payload = json.loads(request.data)
        assert all(q["question_id"] not in str(payload) for q in batch)
        calls.append(payload)
        choices = [
            {"number": i, "choice": "U", "reason": "Not visible"} for i in range(1, len(batch) + 1)
        ]
        msg = {"content": json.dumps({"input_readable": True, "answers": choices})}
        return io.BytesIO(json.dumps({"choices": [{"message": msg}]}).encode())

    monkeypatch.setattr(qa, "urlopen", endpoint)
    with pytest.raises(ValueError, match="exceed"):
        qa.judge(images, prompts, out, "judge", 1)
    assert not calls
    qa.judge(images, prompts, out, "judge", len(expected))
    qa.judge(images, prompts, out, "judge", 1)
    assert len(calls) == len(expected)
    assert len(qa.load_answers(out / "answers.jsonl")) == sum(map(len, expected))


def test_incomplete_images_never_load_model(tmp_path):
    with patch("panobench.evaluate.backend", side_effect=AssertionError):
        info = run("hps", Images(tmp_path), select("hps", limit=1), tmp_path / "out")
    assert info["status"] == "incomplete" and info["valid"] == 0


def test_run_all_adapters_with_synthetic_outputs(tmp_path, monkeypatch):
    """Exercise orchestration and coverage without downloading weights."""
    from panobench import evaluate
    from panobench.metrics.style import style_score
    from panobench.protocol import TASKS, references

    prompts = select(limit=1)
    generate(tmp_path, prompts)
    images = Images(tmp_path)
    qa_prompt = select("qa")[0]
    digest = sha256(images.path(qa_prompt, 42))
    answers = tmp_path / "answers.jsonl"
    write_jsonl(
        answers,
        [
            {
                "question_id": q["question_id"],
                "choice": q["correct_choice_id"],
                "reason": "fixture",
                "model": "test",
                "image_sha256": digest,
            }
            for q in qa.questions()[qa_prompt.id]
        ],
    )
    Image.new("RGB", (64, 32)).save(tmp_path / references()[0])

    def load(self):
        n = {"random20": 20, "horizon8": 8, "horizon4": 4}.get(TASKS[self.task].camera, 0)
        self.project = lambda image: [image] * n
        self.net = {
            "alignment": lambda images, texts: [0.5] * len(images),
            "dino": lambda views: np.ones((len(views), 768)),
            "is": lambda views: np.full((len(views), 1000), 0.001),
            "fid": lambda views: np.ones((len(views), 2048)),
            "style": lambda views, p: style_score([1] * len(views)),
        }.get(self.task, lambda view: 0.7)

    monkeypatch.setattr(evaluate.Evaluator, "load", load)
    out = tmp_path / "results"
    for task in TASKS:
        info = run(
            task,
            images,
            select(task, limit=1),
            out,
            answers=answers,
            references_dir=tmp_path,
            workers=2 if task == "seam" else 1,
        )
        assert info["status"] == "complete"
    assert read_run(out, "fid")[0]["horizon8_fid"] == 0
    assert read_run(out, "style")[1]["style_0001"]["scores"]["compliance"] == 1
    summary = report(out)
    assert summary["status"] == "incomplete"
    assert all(r["estimate"] is None for r in summary["results"])
