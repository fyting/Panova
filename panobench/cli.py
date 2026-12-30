"""Command-line entry point for generation jobs, input checks, scoring and reports."""

import argparse
import sys
from pathlib import Path

from .evaluate import run
from .inputs import Images, load_erp
from .io_utils import write_jsonl
from .metrics.qa import judge
from .protocol import COUNTS, TASKS, select
from .report import report


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="panobench", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    jobs = subs.add_parser("jobs", help="Write JSONL ready for Panova inference")
    check = subs.add_parser("check", help="Decode and validate generated panoramas")
    score = subs.add_parser(
        "score", help="Run a metric with its published inputs and seed schedule"
    )
    ask = subs.add_parser("judge", help="Plan or send QA requests to a configured endpoint")
    summary = subs.add_parser("report", help="Summarize runs and optionally compare paired prompts")

    for sub in (jobs, check, score, ask):
        sub.add_argument(
            "--limit", type=positive, help="First N prompts per set (diagnostics only)"
        )
    for sub in (jobs, check, score):
        sub.add_argument("--split", choices=COUNTS, nargs="+", help="Restrict to these prompt sets")
    for sub in (jobs, check):
        sub.add_argument(
            "--task", choices=TASKS, help="Select exactly the jobs needed for one task"
        )
    for sub in (check, score, ask):
        group = sub.add_mutually_exclusive_group(required=True)
        group.add_argument(
            "--images", type=Path, help="Root containing <prompt_id>/seed_<seed>.png"
        )
        group.add_argument(
            "--manifest", type=Path, nargs="+", help="One or more generation JSONL files"
        )
    for sub in (jobs, score, ask, summary):
        sub.add_argument(
            "--out", type=Path, required=True, help="Jobs file" if sub is jobs else "Run directory"
        )
    score.add_argument("task", choices=TASKS)
    score.add_argument(
        "--workers", type=positive, default=1, help="Parallel CPU workers for seam scoring"
    )
    score.add_argument("--device", default="cuda:0", help="Torch device for learned metrics")
    score.add_argument("--references", type=Path, help="Directory with original Matterport3D ERPs")
    score.add_argument("--answers", type=Path, help="Reviewed QA answers JSONL")
    ask.set_defaults(task="qa", split=None)
    ask.add_argument("--model", required=True, help="Vision judge model ID")
    ask.add_argument(
        "--max-calls", type=positive, help="Enable requests with this budget (default dry run)"
    )
    summary.add_argument("--against", type=Path, help="Baseline run directory")
    return parser.parse_args(argv)


def execute(args):
    if args.command == "report":
        if args.against and not args.against.is_dir():
            raise ValueError("Baseline directory does not exist")
        report(args.out, args.against)
        print(args.out / "report.md")
        return 0

    prompts = select(args.task, args.split, args.limit)
    jobs = [job for p in prompts for job in p.jobs(args.task)]
    if args.command == "jobs":
        write_jsonl(args.out, jobs)
        print(f"{len(prompts)} prompts · {len(jobs)} jobs → {args.out}")
        return 0

    images = Images(args.images, args.manifest)
    if args.command == "check":
        failures = 0
        for p in prompts:
            for seed in p.seeds(args.task):
                try:
                    load_erp(images.path(p, seed))
                except (ValueError, OSError) as e:
                    failures += 1
                    if failures <= 10:
                        print(f"{p.id}/{seed}: {e}", file=sys.stderr)
        print(f"{len(jobs) - failures}/{len(jobs)} valid panoramas")
        return int(failures > 0)
    if args.command == "judge":
        judge(images, prompts, args.out, args.model, args.max_calls)
        return 0

    info = run(
        args.task,
        images,
        prompts,
        args.out,
        device=args.device,
        references_dir=args.references,
        answers=args.answers,
        workers=args.workers,
    )
    report(args.out)
    print(f"{info['valid']}/{len(prompts)} valid prompts → {args.out / 'report.md'}")
    return int(info["status"] != "complete")


def main(argv=None):
    args = parse_args(argv)
    try:
        status = execute(args)
    except (ImportError, KeyError, ValueError, OSError) as e:
        print(f"panobench: {type(e).__name__}: {e}", file=sys.stderr)
        status = 2
    raise SystemExit(status)
