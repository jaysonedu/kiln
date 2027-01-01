from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.batch import generate_batch, load_prompts
from kiln.cli import main
from kiln.generate import StubGenerator
from kiln.serve import build_stub_app


def test_load_prompts_accepts_jsonl_and_plain_lines(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        '{"prompt": "What is LoRA?"}\n\nExplain temperature in text generation.\n{"instruction": "What is a hash map?"}\n',
        encoding="utf-8",
    )
    assert load_prompts(path) == [
        "What is LoRA?",
        "Explain temperature in text generation.",
        "What is a hash map?",
    ]


def test_generate_batch_scores_both_variants() -> None:
    rows = generate_batch(StubGenerator(), ["What is LoRA?"], variant="both", max_tokens=16, temperature=0.0)
    assert rows[0]["base"].startswith("[base]")
    assert rows[0]["adapter"].startswith("[adapter]")
    assert rows[0]["base_metrics"]["completion_length"] > 0


def test_generate_batch_rejects_oversized_and_empty() -> None:
    with pytest.raises(ValueError, match="limited to 8"):
        generate_batch(StubGenerator(), [f"prompt {index}" for index in range(9)])
    with pytest.raises(ValueError, match="must not be empty"):
        generate_batch(StubGenerator(), [])


def test_batch_cli_writes_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "in.jsonl"
    source.write_text('{"prompt": "What is LoRA?"}\n', encoding="utf-8")
    output = tmp_path / "out.jsonl"
    assert main(["batch", "--stub", "--input", str(source), "--output", str(output), "--variant", "both"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "[adapter]" in text
    assert "What is LoRA?" in text
    custom = tmp_path / "custom.jsonl"
    assert (
        main(
            [
                "batch",
                "--stub",
                "--input",
                str(source),
                "--output",
                str(custom),
                "--variant",
                "adapter",
                "--stop",
                "CUSTOM-STOP",
            ]
        )
        == 0
    )
    custom_text = custom.read_text(encoding="utf-8")
    assert "CUSTOM-STOP" not in custom_text
    assert "AFTER-STOP" not in custom_text


def test_batch_api_returns_rows() -> None:
    client = TestClient(build_stub_app())
    response = client.post(
        "/generate/batch",
        json={"prompts": ["What is LoRA?", "Explain what a hash map is."], "variant": "both", "max_tokens": 16, "temperature": 0},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert payload["rows"][0]["adapter"].startswith("[adapter]")
    too_many = client.post("/generate/batch", json={"prompts": [f"p{i}" for i in range(9)]})
    assert too_many.status_code == 422
