from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.serve import build_stub_app
from kiln.summary import build_run_summary


def test_build_run_summary_includes_data_train_eval_and_serve(tmp_path: Path) -> None:
    adapter = tmp_path / "demo"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "train_summary.json").write_text(
        json.dumps(
            {
                "model_name": "distilgpt2",
                "train_examples": 128,
                "val_examples": 32,
                "device": "cpu",
                "metrics": {"train_loss": 4.5},
                "config": {
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "learning_rate": 0.0002,
                    "max_steps": 160,
                    "batch_size": 2,
                    "eval_steps": 40,
                    "seed": 17,
                },
            }
        ),
        encoding="utf-8",
    )
    metrics = tmp_path / "eval_metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "model_name": "distilgpt2",
                "adapter_dir": "checkpoints/demo",
                "base_val_loss": 4.5,
                "adapter_val_loss": 4.1,
                "delta_val_loss": -0.4,
                "adapter_val_perplexity": 60.3,
            }
        ),
        encoding="utf-8",
    )
    report = build_run_summary(
        adapter_dir=adapter,
        adapter_loaded=True,
        model_name="distilgpt2",
        serve={"ready": True, "status": "ok", "generate_calls": 2},
        metrics_path=metrics,
    )
    assert report["data"]["count"] == 160
    assert report["data"]["ok"] is True
    assert report["train"]["settings"]["lora_rank"] == 8
    assert report["train"]["settings"]["max_steps"] == 160
    assert report["eval"]["adapter_val_loss"] == 4.1
    assert report["serve"]["generate_calls"] == 2
    assert report["adapter"]["loaded"] is True


def test_summary_cli_prints_dataset_and_serve_status(capsys) -> None:
    assert main(["summary"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["count"] == 160
    assert payload["serve"]["status"] == "not serving"
    assert "eval" in payload
    assert "train" in payload


def test_summary_cli_help_exits_cleanly() -> None:
    try:
        main(["summary", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_summary_endpoint_and_workshop_panel() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/summary")
    assert response.status_code == 200
    payload = response.json()
    assert payload["data"]["count"] == 160
    assert payload["serve"]["ready"] is True
    assert payload["adapter"]["model_name"] == "stub"
    index = client.get("/")
    assert "run-summary-text" in index.text
    assert "Active run" in index.text
    script = client.get("/ui/app.js")
    assert "/summary" in script.text
