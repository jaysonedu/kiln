from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.data import Example, load_jsonl, split_examples, write_jsonl
from kiln.paths import DEFAULT_INSTRUCTIONS
from kiln.preview import preview_dataset
from kiln.serve import build_stub_app


def test_preview_matches_prepare_split() -> None:
    examples = load_jsonl(DEFAULT_INSTRUCTIONS)
    train, val = split_examples(examples, val_ratio=0.2, seed=17)
    report = preview_dataset(limit=3)
    assert report["total"] == 160
    assert report["train_count"] == len(train) == 128
    assert report["val_count"] == len(val) == 32
    assert report["seed"] == 17
    assert [row["id"] for row in report["train_examples"]] == [item.id for item in train[:3]]
    assert [row["id"] for row in report["val_examples"]] == [item.id for item in val[:3]]
    first = report["train_examples"][0]
    assert first["text"].startswith("### Instruction:\n")
    assert first["instruction"] in first["text"]
    assert first["response"] in first["text"]
    assert first["split"] == "train"


def test_preview_rejects_out_of_range_limit() -> None:
    with pytest.raises(ValueError, match="limit"):
        preview_dataset(limit=0)
    with pytest.raises(ValueError, match="limit"):
        preview_dataset(limit=21)


def test_preview_reports_prepared_split_counts(tmp_path: Path) -> None:
    source = tmp_path / "instructions.jsonl"
    examples = [
        Example(id=f"kt-{i:03d}", instruction=f"Explain topic {i}.", response=f"Topic {i} is a short answer.")
        for i in range(10)
    ]
    write_jsonl(source, examples)
    train, val = split_examples(examples, val_ratio=0.2, seed=17)
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    report = preview_dataset(
        input_path=source,
        train_path=train_path,
        val_path=val_path,
        limit=2,
    )
    assert report["prepared"] is True
    assert report["prepared_train_count"] == 8
    assert report["prepared_val_count"] == 2
    assert report["train_count"] == 8
    assert report["val_count"] == 2


def test_dataset_preview_endpoint() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/dataset/preview?limit=2")
    assert response.status_code == 200
    payload = response.json()
    assert payload["train_count"] + payload["val_count"] == payload["total"] == 160
    assert len(payload["train_examples"]) == 2
    assert len(payload["val_examples"]) == 2
    assert payload["train_examples"][0]["split"] == "train"
    assert payload["val_examples"][0]["split"] == "val"
    bad = client.get("/dataset/preview?limit=0")
    assert bad.status_code == 422


def test_index_exposes_dataset_preview() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "train-preview" in page.text
    assert "eval-preview" in page.text
    assert "dataset-split" in page.text
    script = client.get("/ui/app.js")
    assert "/dataset/preview" in script.text


def test_preview_cli_prints_split(capsys) -> None:
    assert main(["preview", "--limit", "1"]) == 0
    output = capsys.readouterr().out
    assert '"train_count": 128' in output
    assert '"val_count": 32' in output
    assert '"train_examples"' in output
