from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.run_log import latest_run_log
from kiln.serve import build_stub_app


def _write_run(adapter: Path, *, train_loss: float, eval_loss: float, model: str = "distilgpt2") -> None:
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "train_summary.json").write_text(
        json.dumps(
            {
                "model_name": model,
                "train_examples": 8,
                "val_examples": 2,
                "device": "cpu",
                "metrics": {"train_loss": train_loss, "eval_loss": eval_loss},
            }
        ),
        encoding="utf-8",
    )
    (adapter / "loss_history.json").write_text(
        json.dumps(
            {
                "train": [{"step": 1, "loss": train_loss + 0.2}, {"step": 2, "loss": train_loss}],
                "eval": [{"step": 2, "eval_loss": eval_loss}],
            }
        ),
        encoding="utf-8",
    )


def test_latest_run_log_reads_loss_history(tmp_path: Path) -> None:
    older = tmp_path / "smoke"
    newer = tmp_path / "demo"
    _write_run(older, train_loss=5.0, eval_loss=4.8, model="sshleifer/tiny-gpt2")
    _write_run(newer, train_loss=4.5, eval_loss=4.1)
    report = latest_run_log(checkpoints_root=tmp_path)
    assert report["adapter_id"] in {"demo", "smoke"}
    chosen = latest_run_log(adapter_dir=str(newer), checkpoints_root=tmp_path)
    assert chosen["adapter_id"] == "demo"
    assert chosen["last_train"]["loss"] == 4.5
    assert chosen["last_eval"]["eval_loss"] == 4.1
    assert chosen["train"][0]["step"] == 1


def test_run_log_missing_is_error(tmp_path: Path) -> None:
    try:
        latest_run_log(checkpoints_root=tmp_path)
    except FileNotFoundError as exc:
        assert "training log" in str(exc)
    else:
        raise AssertionError("expected missing training log to fail")


def test_train_log_endpoint(tmp_path: Path) -> None:
    adapter = tmp_path / "demo"
    _write_run(adapter, train_loss=4.5, eval_loss=4.1)
    client = TestClient(build_stub_app(checkpoints_root=tmp_path))
    response = client.get("/train/log")
    assert response.status_code == 200
    payload = response.json()
    assert payload["adapter_id"] == "demo"
    assert payload["last_train"]["loss"] == 4.5
    assert payload["eval"][0]["eval_loss"] == 4.1
    empty = TestClient(build_stub_app(checkpoints_root=tmp_path / "missing"))
    missing = empty.get("/train/log")
    assert missing.status_code == 404


def test_index_exposes_run_log() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "run-log" in page.text
    assert "Training log" in page.text
    script = client.get("/ui/app.js")
    assert "/train/log" in script.text
    assert "refreshRunLog" in script.text


def test_log_cli_prints_latest_run(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import cli, run_log

    adapter = tmp_path / "demo"
    _write_run(adapter, train_loss=4.5, eval_loss=4.1)
    monkeypatch.setattr(run_log, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr(cli, "latest_run_log", lambda adapter_dir=None: latest_run_log(adapter_dir, tmp_path))
    assert main(["log"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["adapter_id"] == "demo"
    assert payload["last_eval"]["eval_loss"] == 4.1
