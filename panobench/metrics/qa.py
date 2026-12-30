"""Frozen V7r6 multiple-choice questions. Keep judging separate from local scoring."""

import base64
import io
import json
import os
from collections import defaultdict
from functools import lru_cache
from urllib.request import Request, urlopen

from ..inputs import load_erp
from ..io_utils import DATA, read_jsonl, sha256, write_json, write_jsonl
from ..projection import CANONICAL, NATIVE, canonical
from .seam import periodic_resize


@lru_cache(maxsize=1)
def questions():
    bank = defaultdict(list)
    for question in read_jsonl(DATA / "questions.jsonl"):
        bank[question["prompt_id"]].append(question)
    return dict(bank)


def batches(prompt):
    for card in ("A2", "A3", "A4"):
        batch = [q for q in questions()[prompt.id] if q["card"] == card]
        if batch:
            yield card, batch


def messages(card, batch, image):
    """Expose only the numbered questions, choices, instructions and panorama."""
    lines = ["请回答以下选择题："]
    for number, q in enumerate(batch, 1):
        lines.append(f"{number}. {q['question']}")
        lines.extend(f"{c['id']}. {c['text']}" for c in q["choices"])
    buffer = io.BytesIO()
    canvas = periodic_resize(image, CANONICAL) if image.size == NATIVE else canonical(image)
    canvas.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return [
        {
            "role": "system",
            "content": (DATA / f"{card.lower()}_mcq.txt").read_text(encoding="utf-8"),
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "\n".join(lines)},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + data, "detail": "original"},
                },
            ],
        },
    ]


def validate(q, answer):
    if answer["choice"] not in {"U", *(c["id"] for c in q["choices"])}:
        raise ValueError(f"Unknown choice for {q['question_id']}")
    if not isinstance(answer["reason"], str) or not answer["reason"].strip():
        raise ValueError(f"Missing visual evidence for {q['question_id']}")


def decode(batch, response):
    if response.get("input_readable") is not True:
        raise ValueError("Judge could not read the panorama")
    answers = response["answers"]
    if not isinstance(answers, list) or len(answers) != len(batch):
        raise ValueError("Incomplete answer batch")
    decoded = {}
    for answer in answers:
        i = answer["number"]
        if type(i) is not int or not 1 <= i <= len(batch) or i in decoded:
            raise ValueError("Invalid or duplicate answer number")
        q = batch[i - 1]
        validate(q, answer)
        decoded[i] = {
            "question_id": q["question_id"],
            "choice": answer["choice"],
            "reason": answer["reason"],
        }
    return [decoded[i] for i in range(1, len(batch) + 1)]


def judge(images, prompts, out, model, max_calls):
    """Explicit opt-in only. Resume successful card batches without resending images."""
    pending = []
    answers = []
    known = {}
    bank_digest = sha256(DATA / "questions.jsonl")
    for p in prompts:
        path = images.path(p, 42)
        native = load_erp(path).size == NATIVE
        digest = sha256(path)
        for card, batch in batches(p):
            dest = out / "responses" / f"{p.id}_{card}.json"
            meta = {
                "image_sha256": digest,
                "model": model,
                "bank_sha256": bank_digest,
                "system_sha256": sha256(DATA / f"{card.lower()}_mcq.txt"),
                "resize": "periodic_4k_to_2k" if native else "canonical_2k",
            }
            if dest.exists():
                cached = json.loads(dest.read_text(encoding="utf-8"))
                if cached["meta"] != meta:
                    raise ValueError(
                        f"Image or judge changed for {p.id}. Choose a fresh output directory."
                    )
                decode(batch, cached["response"])
                known[dest] = cached["response"]
            pending.append((path, card, batch, dest, meta))
    count = len(pending) - len(known)
    print(f"{count} new requests, {len(known)} cached")
    if not max_calls:
        return
    if count > max_calls:
        raise ValueError("New requests exceed --max-calls")
    if count:
        endpoint = os.environ["PANOBENCH_QA_URL"]
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["PANOBENCH_QA_KEY"],
        }
    for path, card, batch, dest, meta in pending:
        if dest in known:
            response = known[dest]
        else:
            if sha256(path) != meta["image_sha256"]:
                raise ValueError(f"Input changed: {path}")
            payload = {
                "model": model,
                "messages": messages(card, batch, load_erp(path)),
                "max_tokens": 4096,
                "stream": False,
            }
            request = Request(endpoint, json.dumps(payload).encode(), headers)
            with urlopen(request, timeout=180) as result:
                response = json.loads(json.load(result)["choices"][0]["message"]["content"])
            decode(batch, response)
            write_json(dest, {"meta": meta, "response": response})
        answers.extend({**a, **meta} for a in decode(batch, response))
    write_jsonl(out / "answers.jsonl", answers)


def load_answers(path):
    answers = {}
    expected = {q["question_id"]: q for group in questions().values() for q in group}
    bank_digest = sha256(DATA / "questions.jsonl")
    for row in read_jsonl(path):
        if row.get("bank_sha256", bank_digest) != bank_digest:
            raise ValueError("QA bank does not match the answer file")
        key = row["question_id"]
        if key not in expected or key in answers:
            raise ValueError(f"Unknown or duplicate question: {key}")
        validate(expected[key], row)
        answers[key] = row
    if len({a["model"] for a in answers.values()}) != 1:
        raise ValueError("Expected one QA judge")
    return answers


def grade(prompt, digest, answers):
    results = []
    for q in questions()[prompt.id]:
        key = q["question_id"]
        if key not in answers or answers[key]["image_sha256"] != digest:
            raise ValueError(f"Missing answer or wrong panorama: {key}")
        a = answers[key]
        choice = a["choice"]
        results.append(
            {
                "question_id": key,
                "card": q["card"],
                "facet": q["facet"],
                "choice": choice,
                "correct": choice == q["correct_choice_id"],
                "uncertain": choice == "U",
            }
        )
    return results
