"""Command-line interface: ``mpc <command>``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .config import load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mpc", description=__doc__)
    parser.add_argument("--config", default=None, help="path to a YAML configuration file")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch the pinned public sources (no gated source)")
    p = sub.add_parser("synth", help="generate the synthetic intent-pair paraphrases locally")
    p.add_argument("--model-path", required=True, help="path to the generator GGUF file")
    sub.add_parser("build-data", help="group, de-duplicate and split; write the data card")
    p = sub.add_parser("extract", help="extract hidden activations")
    p.add_argument("--part", choices=["sel", "traincal", "test"], required=True)
    p = sub.add_parser("embed", help="sentence embeddings for the embedding baseline")
    p.add_argument("--part", choices=["pre", "test"], required=True)
    p = sub.add_parser("guards", help="run a pretrained guard model")
    p.add_argument("--kind", choices=["qwen3guard", "harmaug"], required=True)
    p.add_argument("--splits", default="dev_sel,dev_stack,cal")
    sub.add_parser("guard-check", help="check cached, batched and uncached expert scores on dev")
    p = sub.add_parser("select", help="hyper-parameter selection on dev")
    p.add_argument("--baselines-only", action="store_true", help="redo only the baseline grids")
    sub.add_parser("fit", help="fit trained systems, score dev and calibration, lock thresholds")
    sub.add_parser("lock", help="re-lock thresholds from saved dev and calibration scores")
    sub.add_parser("score-test", help="score the test split (only after locking)")
    sub.add_parser("latency", help="measure latency per exchange on this machine")
    sub.add_parser("evaluate", help="recompute every number from the saved per-item scores")
    sub.add_parser("report", help="write the tables and the figure from results/summary.json")
    sub.add_parser("reproduce", help="evaluate + report from the committed per-item scores")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "download":
        from .sources import download_sources

        print(json.dumps(download_sources(cfg), indent=2)[:2000])
    elif args.command == "synth":
        from .synth import generate_synthetic

        generate_synthetic(cfg, Path(args.model_path))
    elif args.command == "build-data":
        from .data import build_items, write_items

        df, card = build_items(cfg)
        write_items(cfg, df, card)
        print(json.dumps(card["fingerprints"], indent=2))
    elif args.command == "extract":
        from .pipeline import step_extract

        step_extract(cfg, args.part)
    elif args.command == "embed":
        from .pipeline import step_embed

        step_embed(cfg, args.part)
    elif args.command == "guards":
        from .pipeline import step_guards

        step_guards(cfg, args.kind, args.splits.split(","))
    elif args.command == "guard-check":
        from .pipeline import step_guard_check

        print(json.dumps(step_guard_check(cfg), indent=2))
    elif args.command == "select":
        from .pipeline import step_select, step_select_baselines

        if args.baselines_only:
            step_select_baselines(cfg)
        else:
            step_select(cfg)
    elif args.command == "fit":
        from .pipeline import step_fit

        step_fit(cfg)
    elif args.command == "lock":
        from .pipeline import step_lock

        step_lock(cfg)
    elif args.command == "score-test":
        from .pipeline import step_score_test

        step_score_test(cfg)
    elif args.command == "latency":
        from .latency import run_latency

        print(json.dumps(run_latency(cfg), indent=2))
    elif args.command in ("evaluate", "reproduce"):
        from .evaluate import run_evaluation

        summary = run_evaluation(cfg)
        print(json.dumps(summary["h1"], indent=2))
        if args.command == "reproduce":
            from .report import write_report

            write_report(cfg)
    elif args.command == "report":
        from .report import write_report

        write_report(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
