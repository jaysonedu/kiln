"""Load, format, split, and summarize the bundled instruction dataset."""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from kiln.paths import (
    DEFAULT_INSTRUCTIONS,
    DEFAULT_STATS,
    DEFAULT_TRAIN,
    DEFAULT_VAL,
    REPO_ROOT,
)

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n{response}"
INFERENCE_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
REQUIRED_FIELDS = ("id", "instruction", "response")


@dataclass(frozen=True)
class Example:
    id: str
    instruction: str
    response: str

    def to_record(self) -> dict[str, str]:
        return {"id": self.id, "instruction": self.instruction, "response": self.response}


@dataclass(frozen=True)
class LengthStats:
    count: int
    min_tokens: int
    median_tokens: float
    max_tokens: int
    mean_tokens: float
    truncated: int
    max_length: int
    truncated_share: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: Path) -> list[Example]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    examples: list[Example] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            example = parse_example(payload, source=f"{path}:{line_no}")
            if example.id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {example.id}")
            seen.add(example.id)
            examples.append(example)
    if not examples:
        raise ValueError(f"Dataset is empty: {path}")
    return examples


def parse_example(payload: Any, source: str = "record") -> Example:
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: expected an object")
    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"{source}: missing fields {missing}")
    values = {field: payload[field] for field in REQUIRED_FIELDS}
    for field, value in values.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{source}: {field} must be a non-empty string")
    return Example(
        id=values["id"].strip(),
        instruction=values["instruction"].strip(),
        response=values["response"].strip(),
    )


def format_example(example: Example) -> str:
    return PROMPT_TEMPLATE.format(
        instruction=example.instruction,
        response=example.response,
    )


def format_prompt(instruction: str) -> str:
    text = instruction.strip()
    if not text:
        raise ValueError("instruction must be a non-empty string")
    return INFERENCE_TEMPLATE.format(instruction=text)


def response_prefix_length(example: Example, tokenizer: Any) -> int:
    """Token count of the instruction prefix, including the response header."""
    prefix = format_prompt(example.instruction)
    encoded = tokenizer(prefix, add_special_tokens=False)
    return len(encoded["input_ids"])


def split_examples(
    examples: Sequence[Example],
    val_ratio: float = 0.2,
    seed: int = 17,
) -> tuple[list[Example], list[Example]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if len(examples) < 2:
        raise ValueError("need at least two examples to split")
    shuffled = list(examples)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_ratio))
    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1
    val = shuffled[:val_count]
    train = shuffled[val_count:]
    train.sort(key=lambda item: item.id)
    val.sort(key=lambda item: item.id)
    return train, val


def write_jsonl(path: Path, examples: Iterable[Example]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_record(), ensure_ascii=False) + "\n")
            count += 1
    return count


def iter_formatted(examples: Iterable[Example]) -> Iterator[str]:
    for example in examples:
        yield format_example(example)


def token_lengths(texts: Sequence[str], tokenizer: Any, max_length: int) -> list[int]:
    lengths: list[int] = []
    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )
        lengths.append(len(encoded["input_ids"]))
    if max_length < 1:
        raise ValueError("max_length must be positive")
    return lengths


def summarize_lengths(lengths: Sequence[int], max_length: int) -> LengthStats:
    if not lengths:
        raise ValueError("no token lengths to summarize")
    truncated = sum(1 for length in lengths if length > max_length)
    return LengthStats(
        count=len(lengths),
        min_tokens=min(lengths),
        median_tokens=float(statistics.median(lengths)),
        max_tokens=max(lengths),
        mean_tokens=round(float(statistics.mean(lengths)), 2),
        truncated=truncated,
        max_length=max_length,
        truncated_share=round(truncated / len(lengths), 4),
    )


def load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prepare_dataset(
    input_path: Path = DEFAULT_INSTRUCTIONS,
    train_path: Path = DEFAULT_TRAIN,
    val_path: Path = DEFAULT_VAL,
    stats_path: Path = DEFAULT_STATS,
    model_name: str = "sshleifer/tiny-gpt2",
    val_ratio: float = 0.2,
    seed: int = 17,
    max_length: int = 256,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    examples = load_jsonl(input_path)
    train, val = split_examples(examples, val_ratio=val_ratio, seed=seed)
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)

    tok = tokenizer if tokenizer is not None else load_tokenizer(model_name)
    train_texts = [format_example(example) for example in train]
    val_texts = [format_example(example) for example in val]
    train_stats = summarize_lengths(token_lengths(train_texts, tok, max_length), max_length)
    val_stats = summarize_lengths(token_lengths(val_texts, tok, max_length), max_length)

    report = {
        "input": _display_path(input_path),
        "model_name": model_name,
        "seed": seed,
        "val_ratio": val_ratio,
        "max_length": max_length,
        "total": len(examples),
        "train_count": len(train),
        "val_count": len(val),
        "train_path": _display_path(train_path),
        "val_path": _display_path(val_path),
        "train_lengths": train_stats.to_dict(),
        "val_lengths": val_stats.to_dict(),
        "template": PROMPT_TEMPLATE,
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)
