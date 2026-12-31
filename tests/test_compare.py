from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.compare import compare_rows, winner_for
from kiln.serve import build_stub_app


def test_winner_prefers_lower_repetition_then_distinct() -> None:
    assert winner_for({"repetition_rate": 0.2, "distinct_1": 0.8}, {"repetition_rate": 0.1, "distinct_1": 0.7}) == "adapter"
    assert winner_for({"repetition_rate": 0.1, "distinct_1": 0.9}, {"repetition_rate": 0.1, "distinct_1": 0.8}) == "base"
    assert winner_for({"repetition_rate": 0.1, "distinct_1": 0.9}, {"repetition_rate": 0.1, "distinct_1": 0.9}) == "tie"


def test_compare_rows_counts_wins() -> None:
    report = compare_rows(
        [
            {
                "prompt": "What is LoRA?",
                "base": "lora lora lora adapter",
                "adapter": "lora adapts a frozen model",
            }
        ]
    )
    assert report["count"] == 1
    assert report["rows"][0]["winner"] == "adapter"
    assert report["wins"]["adapter"] == 1


def test_compare_cli_reads_batch_jsonl(tmp_path: Path) -> None:
    source = tmp_path / "batch.jsonl"
    source.write_text(
        json.dumps(
            {
                "prompt": "What is LoRA?",
                "base": "same same same",
                "adapter": "short clear answer",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "compare.json"
    assert main(["compare", "--input", str(source), "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["wins"]["adapter"] == 1


def test_compare_api_uses_stub_generator() -> None:
    client = TestClient(build_stub_app())
    response = client.post("/compare", json={"prompts": ["What is LoRA?"], "max_tokens": 16, "temperature": 0})
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 1
    assert payload["rows"][0]["winner"] in {"base", "adapter", "tie"}
    missing = client.post("/compare", json={"prompts": []})
    assert missing.status_code == 422
