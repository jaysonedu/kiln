from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.checkpoints import list_adapters, resolve_adapter
from kiln.cli import main
from kiln.serve import build_stub_app


def _write_adapter(root: Path, name: str, model_name: str | None = None) -> Path:
    adapter = root / name
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    if model_name:
        (adapter / "train_summary.json").write_text(
            json.dumps({"model_name": model_name}),
            encoding="utf-8",
        )
    return adapter


def test_list_adapters_skips_dirs_without_adapter_config(tmp_path: Path) -> None:
    _write_adapter(tmp_path, "demo", "distilgpt2")
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    rows = list_adapters(tmp_path)
    assert [row["id"] for row in rows] == ["demo"]
    assert rows[0]["model_name"] == "distilgpt2"
    assert rows[0]["has_summary"] is True


def test_list_adapters_missing_root_is_empty(tmp_path: Path) -> None:
    assert list_adapters(tmp_path / "missing") == []


def test_resolve_adapter_accepts_id_and_rejects_escape(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path, "smoke")
    assert resolve_adapter("smoke", tmp_path) == adapter.resolve()
    with pytest.raises(ValueError, match="checkpoints"):
        resolve_adapter("../outside", tmp_path)
    with pytest.raises(FileNotFoundError, match="No adapter"):
        resolve_adapter("missing", tmp_path)


def test_checkpoints_cli_lists_saved_adapters(tmp_path: Path, capsys) -> None:
    _write_adapter(tmp_path, "demo", "distilgpt2")
    assert main(["checkpoints", "--root", str(tmp_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 1
    assert payload["adapters"][0]["id"] == "demo"


def test_checkpoints_cli_help_exits_cleanly() -> None:
    try:
        main(["checkpoints", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_checkpoint_endpoints_list_and_load(tmp_path: Path) -> None:
    _write_adapter(tmp_path, "demo", "distilgpt2")
    client = TestClient(build_stub_app(checkpoints_root=tmp_path))
    listed = client.get("/checkpoints")
    assert listed.status_code == 200
    payload = listed.json()
    assert payload["count"] == 1
    assert payload["adapters"][0]["id"] == "demo"
    loaded = client.post("/checkpoints/load", json={"id": "demo"})
    assert loaded.status_code == 200
    body = loaded.json()
    assert body["id"] == "demo"
    assert body["adapter_loaded"] is True
    health = client.get("/health").json()
    assert health["adapter_loaded"] is True
    assert str(tmp_path / "demo") in str(health["adapter_dir"])
    missing = client.post("/checkpoints/load", json={"id": "nope"})
    assert missing.status_code == 404
    escaped = client.post("/checkpoints/load", json={"id": "../outside"})
    assert escaped.status_code == 400


def test_index_exposes_checkpoint_picker() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "checkpoint-id" in response.text
    assert "Load adapter" in response.text
    script = client.get("/ui/app.js")
    assert script.status_code == 200
    assert "/checkpoints/load" in script.text
