"""Preview instruction examples and the train/eval split before a run."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from kiln.data import Example, format_example, load_jsonl, split_examples
from kiln.paths import DEFAULT_INSTRUCTIONS, DEFAULT_TRAIN, DEFAULT_VAL, REPO_ROOT

DEFAULT_PREVIEW_LIMIT = 4
MAX_PREVIEW_LIMIT = 20
DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 17


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _example_row(example: Example, split: str) -> dict[str, str]:
    return {
        "id": example.id,
        "split": split,
        "instruction": example.instruction,
        "response": example.response,
        "text": format_example(example),
    }


def _sample(examples: Sequence[Example], split: str, limit: int) -> list[dict[str, str]]:
    return [_example_row(example, split) for example in examples[:limit]]


def preview_dataset(
    input_path: Path = DEFAULT_INSTRUCTIONS,
    train_path: Path = DEFAULT_TRAIN,
    val_path: Path = DEFAULT_VAL,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    limit: int = DEFAULT_PREVIEW_LIMIT,
) -> dict[str, Any]:
    if limit < 1 or limit > MAX_PREVIEW_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_PREVIEW_LIMIT}")
    examples = load_jsonl(input_path)
    train, val = split_examples(examples, val_ratio=val_ratio, seed=seed)
    prepared = train_path.is_file() and val_path.is_file()
    prepared_train_count = None
    prepared_val_count = None
    if prepared:
        prepared_train_count = len(load_jsonl(train_path))
        prepared_val_count = len(load_jsonl(val_path))
    return {
        "input": _display_path(input_path),
        "seed": seed,
        "val_ratio": val_ratio,
        "total": len(examples),
        "train_count": len(train),
        "val_count": len(val),
        "limit": limit,
        "prepared": prepared,
        "prepared_train_count": prepared_train_count,
        "prepared_val_count": prepared_val_count,
        "train_path": _display_path(train_path),
        "val_path": _display_path(val_path),
        "train_examples": _sample(train, "train", limit),
        "val_examples": _sample(val, "val", limit),
    }
