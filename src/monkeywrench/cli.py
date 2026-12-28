"""Command line entry point."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from . import __version__
from .experiment import Experiment, run


def _load(target: str) -> Experiment:
    module, _, name = target.partition(":")
    if not module or not name:
        raise ValueError("the experiment must look like package.module:name")
    sys.path.insert(0, os.getcwd())
    found = getattr(importlib.import_module(module), name)
    if not isinstance(found, Experiment):
        raise ValueError(f"{target} is not an Experiment")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="monkeywrench", description="Chaos testing for agent tools.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("experiment", help="package.module:name of an Experiment")
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds per scenario")
    parser.add_argument("--seed", type=int, help="replay a single seed")
    parser.add_argument("--scenario", action="append", help="only this scenario; repeatable")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per trial")
    parser.add_argument("--no-sleep", action="store_true", help="skip the waiting part of latency faults")
    parser.add_argument("--max-silent", type=float, default=0.0)
    parser.add_argument("--max-crash", type=float, default=1.0)
    parser.add_argument("--max-amplification", type=float)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        experiment = _load(args.experiment)
        if args.scenario:
            missing = set(args.scenario) - experiment.scenarios.keys()
            if missing:
                raise ValueError(f"unknown scenario: {', '.join(sorted(missing))}")
            experiment = replace(experiment, scenarios={n: experiment.scenarios[n] for n in args.scenario})
        seeds = [args.seed] if args.seed is not None else range(args.seeds)
        report = run(
            experiment, seeds=seeds, concurrency=args.concurrency, timeout=args.timeout, sleep=not args.no_sleep
        )
        text = report.to_json() + "\n" if args.format == "json" else report.to_markdown()
        if args.output:
            args.output.write_text(text, "utf-8")
        else:
            sys.stdout.write(text)
    except (ValueError, OSError, ImportError, AttributeError) as failure:
        print(f"monkeywrench: {failure}", file=sys.stderr)
        return 2
    problems = report.problems(
        max_silent=args.max_silent, max_crash=args.max_crash, max_amplification=args.max_amplification
    )
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    return 1 if problems else 0
