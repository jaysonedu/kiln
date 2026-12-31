from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.export import load_metrics, render_export
from kiln.serve import build_stub_app


def _metrics() -> dict:
    return {
        "model_name": "stub",
        "base_val_loss": 2.0,
        "adapter_val_loss": 1.5,
        "delta_val_loss": -0.5,
        "base_val_perplexity": 7.3,
        "adapter_val_perplexity": 4.4,
        "base_text_metrics": {"distinct_1": 0.9, "repetition_rate": 0.1},
        "adapter_text_metrics": {"distinct_1": 0.8, "repetition_rate": 0.2},
        "generations": [
            {
                "prompt": "What is LoRA?",
                "base": "base text",
                "adapter": "adapter text",
                "base_metrics": {"completion_length": 2},
                "adapter_metrics": {"completion_length": 2},
            }
        ],
    }


def test_render_export_json_markdown_and_csv() -> None:
    metrics = _metrics()
    assert '"model_name": "stub"' in render_export(metrics, "json")
    markdown = render_export(metrics, "md")
    assert "What is LoRA?" in markdown
    csv_text = render_export(metrics, "csv")
    assert "base_val_loss" in csv_text
    assert "What is LoRA?" in csv_text
    with pytest.raises(ValueError, match="format must be"):
        render_export(metrics, "xml")


def test_export_cli_writes_csv(tmp_path: Path) -> None:
    source = tmp_path / "eval_metrics.json"
    source.write_text(json.dumps(_metrics()), encoding="utf-8")
    output = tmp_path / "eval.csv"
    assert main(["export", "--format", "csv", "--input", str(source), "--output", str(output)]) == 0
    assert "adapter_val_loss" in output.read_text(encoding="utf-8")
    assert load_metrics(source)["model_name"] == "stub"


def test_export_api_returns_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "eval_metrics.json"
    source.write_text(json.dumps(_metrics()), encoding="utf-8")
    monkeypatch.setattr("kiln.serve.DEFAULT_METRICS", source)
    client = TestClient(build_stub_app())
    response = client.get("/eval/export", params={"format": "csv"})
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "base_val_loss" in response.text
    missing = client.get("/eval/export", params={"format": "xml"})
    assert missing.status_code == 422


def test_export_api_missing_metrics_is_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kiln.serve.DEFAULT_METRICS", tmp_path / "missing.json")
    client = TestClient(build_stub_app())
    response = client.get("/eval/export", params={"format": "json"})
    assert response.status_code == 404
