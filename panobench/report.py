"""Aggregate complete prompt groups. Every interval resamples prompts, never views."""

import json
from collections import Counter, defaultdict

import numpy as np

from .io_utils import DATA, read_jsonl, sha256, write_json, write_text
from .metrics.qa import questions
from .protocol import GENERAL, STYLE, TASKS, select, style_group

BOOTSTRAP_SEED = 20261023
DRAWS = 10_000


def estimate(values, weights, strata, seed):
    """Ratio of totals with a stratified percentile interval, reusable for paired deltas."""
    x, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    center = float(np.average(x, weights=w))
    if len(x) < 2:
        return center, None
    rng = np.random.default_rng(seed)
    numerator, denominator = np.zeros((2, DRAWS))
    for name in sorted(set(strata)):
        ids = np.flatnonzero(np.asarray(strata) == name)
        for start in range(0, DRAWS, 500):
            batch = slice(start, start + 500)
            sampled = rng.choice(ids, size=(500, len(ids)))
            numerator[batch] += (x[sampled] * w[sampled]).sum(axis=1)
            denominator[batch] += w[sampled].sum(axis=1)
    valid = denominator > 0
    return center, np.quantile(numerator[valid] / denominator[valid], [0.025, 0.975]).tolist()


def read_run(root, task):
    folder = root / task
    path = folder / "run.json"
    if not path.is_file():
        return {}, {}
    meta = json.loads(path.read_text())
    if meta["status"] == "running":
        return meta, {}
    results = folder / "results.jsonl"
    if (
        meta["task"] != task
        or sha256(results) != meta["results_sha256"]
        or meta["data_sha256"] != sha256(DATA / "checksums.json")
    ):
        raise ValueError(f"Changed data or results: {folder}")
    records = list(read_jsonl(results))
    rows = {r["prompt_id"]: r for r in records}
    allowed = {p.id: p for p in select(task)}
    if (
        list(rows) != meta["prompts"]
        or len(rows) != len(records)
        or not rows.keys() <= allowed.keys()
    ):
        raise ValueError(f"Inconsistent prompt coverage: {folder}")
    for key, row in rows.items():
        if row["seeds"] != list(allowed[key].seeds(task)):
            raise ValueError(f"Inconsistent seeds for {key}")
    return meta, rows


def scopes(task):
    # Prompt labels in the original scorer sort differently from the public file order.
    order = json.loads((DATA / "bootstrap_order.json").read_text())
    prompts = []
    for split in TASKS[task].splits:
        members = select(task, [split])
        if split in order:
            members = [members[i - 1] for i in order[split]]
        prompts.extend(members)
    if TASKS[task].splits == (GENERAL, STYLE):
        yield "overall", prompts
        for split in (GENERAL, STYLE):
            yield split, [p for p in prompts if p.split == split]
    else:
        yield prompts[0].split, prompts
    if STYLE in TASKS[task].splits:
        groups = defaultdict(list)
        for p in prompts:
            if p.split == STYLE:
                groups[style_group(p)].append(p)
        for group, members in groups.items():
            yield f"style/{group}", members


def qa_groups(q):
    yield "all"
    yield q["card"]
    if q["card"] == "A3":
        yield "count" if q["facet"] == "count" else "attributes"


def observations(task, prompts, rows):
    """Each row contributes a prompt mean and its weight to a named estimate."""
    groups = defaultdict(dict)
    for p in prompts:
        row = rows.get(p.id, {})
        valid = row.get("status") == "complete"
        if task == "qa":
            by_group = defaultdict(list)
            for q in row["questions"] if valid else questions()[p.id]:
                for group in qa_groups(q):
                    by_group[group].append(q)
            for group, items in by_group.items():
                n = len(items)
                accuracy = sum(q["correct"] for q in items) / n if valid else None
                unsure = sum(q["uncertain"] for q in items) / n if valid else None
                groups[group, "item_accuracy"][p.id] = (accuracy, n)
                groups[group, "uncertain_rate"][p.id] = (unsure, n)
        else:
            for name in TASKS[task].outputs:
                value = row["scores"][name] if valid and task != "fid" else None
                groups["all", name][p.id] = (value, 1)
    return groups


def summarize(task, meta, rows, other=None):
    for scope, prompts in scopes(task):
        current = observations(task, prompts, rows)
        baseline = observations(task, prompts, other[1]) if other else {}
        splits = {p.id: p.split for p in prompts}
        for (group, name), data in current.items():
            label = scope if group == "all" else f"{scope}/{group}"
            if "/" in label and not rows:
                continue
            statuses = Counter(rows.get(k, {}).get("status", "missing") for k in data)
            valid = statuses["complete"]
            status = meta.get("status", "not_run")
            if rows:
                status = "complete" if valid == len(data) else "incomplete"
            result = {
                "task": task,
                "metric": name,
                "scope": label,
                "status": status,
                "expected": len(data),
                "valid": valid,
                "invalid": statuses["invalid"],
                "missing": statuses["missing"],
                "estimate": None,
                "ci95": None,
            }
            if task == "qa":
                result["questions"] = sum(w for _, w in data.values())
            if valid == len(data):
                # Resample all QA panoramas, giving absent facets zero weight.
                keys = list(splits if task == "qa" else data)
                values, weights = zip(*(data.get(k, (0, 0)) for k in keys))
                strata = [splits[k] for k in keys]
                seed = 0 if task == "style" else BOOTSTRAP_SEED
                if task == "fid":
                    result["estimate"] = meta["horizon8_fid"]
                else:
                    result["estimate"], result["ci95"] = estimate(values, weights, strata, seed)
                if other:
                    b = baseline[group, name]
                    if all(other[1].get(k, {}).get("status") == "complete" for k in data):
                        if task == "fid":
                            if any(
                                rows[k]["reference_sha256"] != other[1][k]["reference_sha256"]
                                for k in data
                            ):
                                raise ValueError("Cannot compare different FID reference sets")
                            result["delta"] = result["estimate"] - other[0]["horizon8_fid"]
                            result["delta_ci95"] = None
                        else:
                            diffs = [data[k][0] - b[k][0] if k in data else 0 for k in keys]
                            result["delta"], result["delta_ci95"] = estimate(
                                diffs, weights, strata, seed
                            )
            yield result


NAMES = {
    "cyclic_ds": "G1 Cyclic-DS ↓",
    "rgb_l1": "G2 RGB-L1 ↓",
    "qwen_t_erp": "Qwen-T-ERP ↑",
    "style_control": "Style Control ↑",
    "compliance": "Style compliance ↑",
    "q_realign_lite": "Q-ReAlign-Lite ↑",
    "q_align": "Q-Align ↑",
    "hpsv3pp": "HPSv3++ ↑",
    "dino_distance": "DINOv2 distance ↑",
    "panorama_is": "Panorama IS ↑",
    "horizon8_fid": "Horizon8-FID ↓",
    "item_accuracy": "VQA ↑",
    "uncertain_rate": "Uncertain rate",
}


# Table 11 order and display precision.
PAPER_METRICS = (
    ("qwen_t_erp", "Qwen-T-ERP ↑", ".4f"),
    ("cyclic_ds", "G1 Cyclic-DS ↓", ".4f"),
    ("rgb_l1", "G2 RGB-L1 ↓", ".4f"),
    ("style_control", "Style Control ↑", ".2f"),
    ("q_realign_lite", "Q-ReAlign-Lite ↑", ".4f"),
    ("q_align", "Q-Align ↑", ".4f"),
    ("hpsv3pp", "HPSv3++ ↑", ".4f"),
    ("dino_distance", "DINO ↑", ".4f"),
    ("panorama_is", "IS ↑", ".4f"),
    ("horizon8_fid", "Horizon8-FID ↓", ".2f"),
    ("item_accuracy", "VQA ↑", ".2%"),
)


def paper_table(results):
    """Show only full-scope scores, even when one split or group finished early."""
    values = {
        r["metric"]: r["estimate"]
        for r in results
        if "/" not in r["scope"]
        and (r["task"] not in ("seam", "alignment") or r["scope"] == "overall")
    }
    lines = ["## Table 11 metrics", "", "| Metric | Score |", "| --- | ---: |"]
    for key, name, spec in PAPER_METRICS:
        score = values.get(key)
        value = format(score, spec) if score is not None else "—"
        lines.append(f"| {name} | {value} |")
    return [*lines, ""]


def markdown(summary):
    def number(row, key):
        val = row.get(key)
        if val is None:
            return "—"
        ci = row.get("ci95" if key == "estimate" else "delta_ci95")
        interval = f" [{ci[0]:.5f}, {ci[1]:.5f}]" if ci else ""
        return f"{val:.5f}" + interval

    lines = [
        "# Panobench",
        "",
        f"Run `{summary['run']}` · {summary['status']}",
        "",
        "A dash means no estimate. Detailed tables count complete prompts and show rates as fractions.",
        "",
    ]
    lines.extend(paper_table(summary["results"]))
    comparison = summary.get("against")
    if comparison:
        lines.extend([f"Differences subtract `{comparison}` from the current run.", ""])
    for detail, title in [(False, "Results"), (True, "Style and question groups")]:
        section = [r for r in summary["results"] if ("/" in r["scope"]) == detail]
        if not section:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| Scope | Metric | Prompts | Status | Estimate [95% CI] |"
                + (" Difference [95% CI] |" if comparison else ""),
                "| --- | --- | ---: | --- | ---: |" + (" ---: |" if comparison else ""),
            ]
        )
        for r in section:
            scope = r["scope"].replace("_", " ").title()
            name = NAMES[r["metric"]]
            lines.append(
                f"| {scope} | {name} | {r['valid']}/{r['expected']} | {r['status']} | "
                f"{number(r, 'estimate')} |" + (f" {number(r, 'delta')} |" if comparison else "")
            )
        lines.append("")
    return "\n".join(lines)


def report(out, against=None):
    results = []
    seen = {}
    models = set()
    for task in TASKS:
        meta, rows = read_run(out, task)
        if meta.get("model_id"):
            models.add(meta["model_id"])
        if len(models) > 1:
            raise ValueError("Different model IDs in one run directory")
        other = read_run(against, task) if against else None
        if task == "qa" and other and rows and other[1] and meta["judge"] != other[0]["judge"]:
            raise ValueError("QA comparison requires the same judge")
        # A shared seed must always identify the same generated file across metrics.
        for pid, row in rows.items():
            for seed, digest in zip(row["seeds"], row.get("image_sha256", [])):
                if seen.setdefault((pid, seed), digest) != digest:
                    raise ValueError(
                        f"Different inputs for {pid}, seed {seed}. Use one run per model."
                    )
        results.extend(summarize(task, meta, rows, other))
    if not any(r["status"] != "not_run" for r in results):
        raise ValueError(f"No results in {out}")
    complete = all(r["status"] == "complete" for r in results)
    summary = {
        "run": out.resolve().name,
        "model_id": next(iter(models), None),
        "status": "complete" if complete else "incomplete",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "style_seed": 0, "draws": DRAWS, "unit": "prompt"},
        "results": results,
    }
    if against:
        summary["against"] = against.resolve().name
    write_json(out / "summary.json", summary)
    write_text(out / "report.md", markdown(summary))
    return summary
