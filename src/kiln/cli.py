"""Command-line entry point for kiln."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kiln.config import DEFAULT_CONFIG, load_config
from kiln.data import prepare_dataset
from kiln.paths import DEFAULT_INSTRUCTIONS, DEFAULT_STATS, DEFAULT_TRAIN, DEFAULT_VAL
from kiln.train import train_lora


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kiln",
        description="Prepare data, LoRA-train, evaluate, and serve a small CPU language model.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Format the instruction JSONL, write splits, and report token stats.")
    prepare.add_argument("--input", type=Path, default=DEFAULT_INSTRUCTIONS)
    prepare.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN)
    prepare.add_argument("--val-path", type=Path, default=DEFAULT_VAL)
    prepare.add_argument("--stats-path", type=Path, default=DEFAULT_STATS)
    prepare.add_argument("--model-name", default="sshleifer/tiny-gpt2")
    prepare.add_argument("--val-ratio", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=17)
    prepare.add_argument("--max-length", type=int, default=256)

    train = sub.add_parser("train", help="LoRA fine-tune the configured causal LM on CPU.")
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare_dataset(
            input_path=args.input,
            train_path=args.train_path,
            val_path=args.val_path,
            stats_path=args.stats_path,
            model_name=args.model_name,
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_length=args.max_length,
        )
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "train":
        config = load_config(args.config)
        summary = train_lora(config)
        json.dump(summary, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2
