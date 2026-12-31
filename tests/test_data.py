from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiln.data import (
    Example,
    format_example,
    format_prompt,
    load_jsonl,
    parse_example,
    prepare_dataset,
    split_examples,
    summarize_lengths,
    write_jsonl,
)
from kiln.paths import DEFAULT_INSTRUCTIONS


class FakeTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = True, truncation: bool = False):
        tokens = text.split()
        if add_special_tokens:
            tokens = ["<s>", *tokens, "</s>"]
        return {"input_ids": list(range(len(tokens)))}


def test_bundled_dataset_has_expected_size_and_unique_ids() -> None:
    examples = load_jsonl(DEFAULT_INSTRUCTIONS)
    assert 80 <= len(examples) <= 200
    ids = [example.id for example in examples]
    assert len(ids) == len(set(ids))
    assert all(example.instruction and example.response for example in examples)


def test_format_example_uses_instruction_template() -> None:
    example = Example(
        id="kt-test",
        instruction="Explain what a hash map is.",
        response="A hash map stores key-value pairs.",
    )
    text = format_example(example)
    assert text.startswith("### Instruction:\nExplain what a hash map is.")
    assert "### Response:\nA hash map stores key-value pairs." in text
    assert format_prompt(example.instruction).endswith("### Response:\n")


def test_parse_example_rejects_missing_fields() -> None:
    with pytest.raises(ValueError, match="missing fields"):
        parse_example({"id": "x", "instruction": "hi"})


def test_split_is_deterministic_and_covers_all_examples() -> None:
    examples = [
        Example(id=f"kt-{i:03d}", instruction=f"Q{i}", response=f"A{i}") for i in range(10)
    ]
    train_a, val_a = split_examples(examples, val_ratio=0.2, seed=17)
    train_b, val_b = split_examples(examples, val_ratio=0.2, seed=17)
    assert [item.id for item in train_a] == [item.id for item in train_b]
    assert [item.id for item in val_a] == [item.id for item in val_b]
    assert len(val_a) == 2
    assert len(train_a) == 8
    assert {item.id for item in train_a}.isdisjoint({item.id for item in val_a})
    assert {item.id for item in train_a} | {item.id for item in val_a} == {item.id for item in examples}


def test_prepare_dataset_writes_splits_and_stats(tmp_path: Path) -> None:
    source = tmp_path / "instructions.jsonl"
    examples = [
        Example(id=f"kt-{i:03d}", instruction=f"Explain topic {i}.", response=f"Topic {i} is a short answer.")
        for i in range(10)
    ]
    write_jsonl(source, examples)
    report = prepare_dataset(
        input_path=source,
        train_path=tmp_path / "train.jsonl",
        val_path=tmp_path / "val.jsonl",
        stats_path=tmp_path / "stats.json",
        tokenizer=FakeTokenizer(),
        max_length=32,
    )
    assert report["total"] == 10
    assert report["train_count"] + report["val_count"] == 10
    assert (tmp_path / "train.jsonl").is_file()
    stats = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert stats["train_lengths"]["count"] == report["train_count"]
    assert "median_tokens" in stats["val_lengths"]


def test_summarize_lengths_counts_truncation() -> None:
    stats = summarize_lengths([10, 20, 40], max_length=25)
    assert stats.count == 3
    assert stats.min_tokens == 10
    assert stats.max_tokens == 40
    assert stats.truncated == 1
    assert stats.truncated_share == pytest.approx(1 / 3, rel=1e-3)


def test_load_jsonl_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "dup.jsonl"
    path.write_text(
        '{"id":"a","instruction":"Q","response":"A"}\n{"id":"a","instruction":"Q2","response":"A2"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate id"):
        load_jsonl(path)
