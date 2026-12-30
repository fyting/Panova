from collections import Counter

import pytest
from panobench.inputs import Images
from panobench.io_utils import write_jsonl
from panobench.metrics.qa import batches as question_batches
from panobench.metrics.qa import questions
from panobench.protocol import (
    COUNTS,
    SEEDS,
    STYLE,
    TASKS,
    alignment_batches,
    catalog,
    references,
    select,
    style_group,
    styles,
)


def test_quality_manifest_prefers_original_over_resized_copy(tmp_path):
    prompts = [select(t)[0] for t in ("realign", "dino")]
    manifest = tmp_path / "generations.jsonl"
    write_jsonl(
        manifest,
        [
            {"prompt_id": p.id, "seed": 42, "image_path": "2k.png", "native_image_path": "1k.png"}
            for p in prompts
        ],
    )
    images = Images(manifests=[manifest])
    assert images.path(prompts[0], 42) == tmp_path / "1k.png"
    assert images.path(prompts[1], 42) == tmp_path / "2k.png"


def test_release_data_and_coverage():
    assert len({p.text for p in catalog()}) == len({p.id for p in catalog()}) == 2261
    assert Counter(p.split for p in catalog()) == COUNTS
    assert sum(len(p.seeds()) for p in catalog()) == 5213
    assert {t: sum(len(p.seeds(t)) for p in select(t)) for t in TASKS} == {
        "seam": 3136,
        "alignment": 3136,
        "style": 311,
        "realign": 400,
        "qalign": 400,
        "hps": 400,
        "dino": 400,
        "is": 400,
        "fid": 1092,
        "qa": 185,
    }
    assert len(set(references())) == 1092
    assert all("/" not in f and f.endswith(".jpg") for f in references())
    assert len(styles()["targets"]) == 11
    assert set(styles()["targets"]) == {style_group(p) for p in select("style")}
    assert len(styles()["groups"]) == 311
    for native in (False, True):
        chunks = alignment_batches(native)
        assert len(chunks) == 392 and all(len(c) == 8 for c in chunks)
        assert sorted(j for chunk in chunks for j in chunk) == sorted(
            (p.id, seed) for p in select("alignment") for seed in SEEDS
        )
    assert select("style")[0].seeds("style") == (42,)
    assert select("style")[0].seeds("seam") == SEEDS
    with pytest.raises(ValueError):
        select("hps", [STYLE])


def test_question_bank():
    assert set(questions()) == {p.id for p in select("qa")}
    qs = [q for group in questions().values() for q in group]
    assert len({q["question_id"] for q in qs}) == len(qs) == 543
    assert Counter(q["card"] for q in qs) == {"A2": 200, "A3": 215, "A4": 128}
    assert sum(q["facet"] == "count" for q in qs) == 26
    assert sum(len(list(question_batches(p))) for p in select("qa")) == 461
    for q in qs:
        assert q["correct_choice_id"] in [c["id"] for c in q["choices"]]
        assert set(q) == {
            "question_id",
            "prompt_id",
            "card",
            "facet",
            "question",
            "choices",
            "correct_choice_id",
        }


def test_manifest_join_and_conflicts(tmp_path):
    p = select("qa")[0]
    path = tmp_path / "test.jsonl"
    row = {"prompt_id": p.id, "seed": 42, "image_path": "test.png"}
    write_jsonl(path, [row])
    assert Images(manifests=[path]).path(p, 42) == tmp_path / "test.png"
    write_jsonl(path, [dict(row, prompt_id="legacy", prompt=p.text)])
    assert Images(manifests=[path]).path(p, 42) == tmp_path / "test.png"
    for bad in ([row, row], [dict(row, prompt="edited")], [dict(row, seed=123)]):
        write_jsonl(path, bad)
        with pytest.raises(ValueError):
            Images(manifests=[path])
