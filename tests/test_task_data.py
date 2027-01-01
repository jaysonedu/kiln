from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiln.cli import main
from kiln.data import load_jsonl
from kiln.task_data import (
    SPLIT_SIZES,
    SPLITS,
    TASK_DIR,
    TEMPLATES,
    build_splits,
    check_leakage,
    format_answer,
    load_split,
    write_splits,
)


def test_bundled_splits_match_generator() -> None:
    built = build_splits()
    for split in SPLITS:
        assert load_split(split) == built[split]
        assert len(built[split]) == SPLIT_SIZES[split]


def test_splits_share_no_commands_targets_or_phrasings() -> None:
    report = check_leakage({split: load_split(split) for split in SPLITS})
    assert report["ok"]
    assert set(report["overlaps"].values()) == {0}
    assert report["unseen_values"] == {}
    phrasings = [text for split in SPLITS for text in TEMPLATES[split]]
    assert len(phrasings) == len(set(phrasings))


def test_leakage_check_catches_a_copied_row() -> None:
    splits = build_splits()
    splits["test"] = [*splits["test"], splits["train"][0]]
    report = check_leakage(splits)
    assert not report["ok"]
    assert all(count == 1 for count in report["overlaps"].values())


def test_rows_load_as_training_examples() -> None:
    rows = load_split("test")
    examples = load_jsonl(TASK_DIR / "test.jsonl")
    assert [example.response for example in examples] == [format_answer(row.fields) for row in rows]


def test_unknown_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown split"):
        load_split("holdout")


def test_task_cli_builds_and_describes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["task", "--root", str(tmp_path)]) == 1
    capsys.readouterr()
    assert main(["task", "--build", "--root", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["name"] == "home-commands"
    assert report["splits"]["test"]["examples"] == 120
    assert write_splits(tmp_path) == report
