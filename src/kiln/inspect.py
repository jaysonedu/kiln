"""Tokenizer-free quality checks for the bundled instruction set."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from kiln.data import Example, load_jsonl
from kiln.paths import ARTIFACTS_DIR, DEFAULT_INSTRUCTIONS, REPO_ROOT

DEFAULT_QUALITY = ARTIFACTS_DIR / "data_quality.json"
PROMPT_HEADS = ("what", "explain", "why", "give", "describe")
SHORT_RESPONSE_WORDS = 12
LONG_RESPONSE_WORDS = 80
LONG_INSTRUCTION_WORDS = 24


def _word_stats(lengths: Sequence[int]) -> dict[str, float | int]:
    if not lengths:
        raise ValueError("no lengths to summarize")
    return {
        "count": len(lengths),
        "min": min(lengths),
        "median": float(statistics.median(lengths)),
        "max": max(lengths),
        "mean": round(float(statistics.mean(lengths)), 2),
    }


def prompt_head(instruction: str) -> str:
    words = instruction.strip().split()
    if not words:
        return "other"
    head = words[0].lower().rstrip("?:,.")
    return head if head in PROMPT_HEADS else "other"


def inspect_examples(examples: Sequence[Example]) -> dict[str, Any]:
    if not examples:
        raise ValueError("no examples to inspect")

    ids = [example.id for example in examples]
    instructions = [example.instruction.strip() for example in examples]
    responses = [example.response.strip() for example in examples]
    folded = [text.casefold() for text in instructions]

    instruction_words = [len(text.split()) for text in instructions]
    response_words = [len(text.split()) for text in responses]
    heads = Counter(prompt_head(text) for text in instructions)

    duplicate_ids = sorted({item for item in ids if ids.count(item) > 1})
    duplicate_instructions = sorted(
        {text for text, folded_text in zip(instructions, folded, strict=True) if folded.count(folded_text) > 1}
    )
    short_responses = [
        example.id
        for example, length in zip(examples, response_words, strict=True)
        if length < SHORT_RESPONSE_WORDS
    ]
    long_responses = [
        example.id
        for example, length in zip(examples, response_words, strict=True)
        if length > LONG_RESPONSE_WORDS
    ]
    long_instructions = [
        example.id
        for example, length in zip(examples, instruction_words, strict=True)
        if length > LONG_INSTRUCTION_WORDS
    ]

    flags: list[dict[str, Any]] = []
    if duplicate_ids:
        flags.append({"kind": "duplicate_id", "ids": duplicate_ids})
    if duplicate_instructions:
        flags.append({"kind": "duplicate_instruction", "instructions": duplicate_instructions})
    if short_responses:
        flags.append({"kind": "short_response", "ids": short_responses, "max_words": SHORT_RESPONSE_WORDS - 1})
    if long_responses:
        flags.append({"kind": "long_response", "ids": long_responses, "min_words": LONG_RESPONSE_WORDS + 1})
    if long_instructions:
        flags.append({"kind": "long_instruction", "ids": long_instructions, "min_words": LONG_INSTRUCTION_WORDS + 1})

    return {
        "count": len(examples),
        "unique_ids": len(set(ids)),
        "unique_instructions": len(set(folded)),
        "unique_responses": len(set(responses)),
        "instruction_words": _word_stats(instruction_words),
        "response_words": _word_stats(response_words),
        "prompt_heads": {key: heads.get(key, 0) for key in (*PROMPT_HEADS, "other")},
        "flags": flags,
        "ok": not flags,
    }


def inspect_dataset(
    input_path: Path = DEFAULT_INSTRUCTIONS,
    report_path: Path = DEFAULT_QUALITY,
) -> dict[str, Any]:
    examples = load_jsonl(input_path)
    report = inspect_examples(examples)
    report["input"] = _display_path(input_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)
