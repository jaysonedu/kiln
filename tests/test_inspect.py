from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiln.data import Example, write_jsonl
from kiln.inspect import inspect_dataset, inspect_examples, prompt_head
from kiln.paths import DEFAULT_INSTRUCTIONS


def _example(index: int, instruction: str, response: str) -> Example:
    return Example(id=f"kt-{index:03d}", instruction=instruction, response=response)


def test_prompt_head_buckets_common_openers() -> None:
    assert prompt_head("What is LoRA?") == "what"
    assert prompt_head("Explain hashing.") == "explain"
    assert prompt_head("Why mask labels?") == "why"
    assert prompt_head("Give a short definition.") == "give"
    assert prompt_head("Describe attention.") == "describe"
    assert prompt_head("Name the eval split.") == "other"


def test_inspect_examples_reports_word_stats_and_heads() -> None:
    examples = [
        _example(1, "What is a hash map?", "A hash map stores keys and values in buckets so lookup stays cheap on average."),
        _example(2, "Explain a process.", "A process owns memory and operating system resources on one machine at a time."),
        _example(3, "Why use Big-O?", "Big-O describes how cost grows with input size for an algorithm under study."),
    ]
    report = inspect_examples(examples)
    assert report["count"] == 3
    assert report["unique_instructions"] == 3
    assert report["ok"] is True
    assert report["flags"] == []
    assert report["prompt_heads"]["what"] == 1
    assert report["prompt_heads"]["explain"] == 1
    assert report["prompt_heads"]["why"] == 1
    assert report["response_words"]["min"] >= 12


def test_inspect_examples_flags_duplicate_instructions_and_short_answers() -> None:
    examples = [
        _example(1, "What is LoRA?", "Tiny."),
        _example(2, "what is lora?", "A longer answer about adapters that still stays readable for a tutor."),
        _example(3, "Explain attention.", "Attention mixes token representations with learned weights over the sequence."),
    ]
    report = inspect_examples(examples)
    kinds = {flag["kind"] for flag in report["flags"]}
    assert report["ok"] is False
    assert "duplicate_instruction" in kinds
    assert "short_response" in kinds
    short = next(flag for flag in report["flags"] if flag["kind"] == "short_response")
    assert "kt-001" in short["ids"]


def test_inspect_dataset_writes_quality_report(tmp_path: Path) -> None:
    source = tmp_path / "instructions.jsonl"
    write_jsonl(
        source,
        [
            _example(1, "What is a thread?", "A thread is a lighter execution unit that shares process memory with siblings."),
            _example(2, "Explain UDP.", "UDP sends datagrams without a delivery guarantee or any connection setup step."),
        ],
    )
    report_path = tmp_path / "quality.json"
    report = inspect_dataset(input_path=source, report_path=report_path)
    written = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["count"] == 2
    assert written["input"].endswith("instructions.jsonl")
    assert written["ok"] is True


def test_bundled_dataset_passes_quality_checks() -> None:
    from kiln.data import load_jsonl

    report = inspect_examples(load_jsonl(DEFAULT_INSTRUCTIONS))
    assert report["count"] == 160
    assert report["unique_ids"] == 160
    assert report["unique_instructions"] == 160
    assert report["unique_responses"] == 160
    assert report["ok"] is True
    assert report["response_words"]["min"] >= 12
    assert report["prompt_heads"]["what"] > 0


def test_inspect_examples_rejects_empty() -> None:
    with pytest.raises(ValueError, match="no examples"):
        inspect_examples([])
