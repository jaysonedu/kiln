from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.checkpoints import list_adapters
from kiln.cli import main
from kiln.notes import load_note, save_note
from kiln.serve import build_stub_app
from kiln.summary import build_run_summary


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


def test_save_and_load_note(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path, "demo")
    assert load_note(adapter) == ""
    saved = save_note(adapter, "  CPU demo on distilgpt2.  ")
    assert saved == "CPU demo on distilgpt2."
    assert load_note(adapter) == "CPU demo on distilgpt2."
    cleared = save_note(adapter, "   ")
    assert cleared == ""
    assert load_note(adapter) == ""


def test_save_note_rejects_long_text(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path, "demo")
    try:
        save_note(adapter, "x" * 281)
    except ValueError as exc:
        assert "280" in str(exc)
    else:
        raise AssertionError("expected a long note to fail")


def test_list_adapters_includes_note(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path, "demo", "distilgpt2")
    save_note(adapter, "First CPU adapter.")
    rows = list_adapters(tmp_path)
    assert rows[0]["note"] == "First CPU adapter."


def test_notes_cli_reads_and_writes(tmp_path: Path, capsys) -> None:
    _write_adapter(tmp_path, "demo")
    assert main(["notes", "--adapter", "demo", "--root", str(tmp_path)]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["note"] == ""
    assert main(["notes", "--adapter", "demo", "--root", str(tmp_path), "--text", "Keep this adapter."]) == 0
    written = json.loads(capsys.readouterr().out)
    assert written["note"] == "Keep this adapter."
    assert main(["notes", "--adapter", "missing", "--root", str(tmp_path)]) == 1


def test_notes_cli_help_exits_cleanly() -> None:
    try:
        main(["notes", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_note_endpoints_and_summary(tmp_path: Path) -> None:
    _write_adapter(tmp_path, "demo", "distilgpt2")
    client = TestClient(build_stub_app(checkpoints_root=tmp_path))
    missing = client.get("/checkpoints/note", params={"id": "nope"})
    assert missing.status_code == 404
    saved = client.put("/checkpoints/note", json={"id": "demo", "note": "Workshop adapter."})
    assert saved.status_code == 200
    assert saved.json()["note"] == "Workshop adapter."
    listed = client.get("/checkpoints").json()
    assert listed["adapters"][0]["note"] == "Workshop adapter."
    loaded = client.post("/checkpoints/load", json={"id": "demo"})
    assert loaded.status_code == 200
    assert loaded.json()["note"] == "Workshop adapter."
    summary = build_run_summary(adapter_dir=tmp_path / "demo", adapter_loaded=True, model_name="distilgpt2")
    assert summary["adapter"]["note"] == "Workshop adapter."
    too_long = client.put("/checkpoints/note", json={"id": "demo", "note": "x" * 281})
    assert too_long.status_code == 400


def test_index_exposes_adapter_note() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert "adapter-note" in response.text
    assert "Save note" in response.text
    script = client.get("/ui/app.js")
    assert "/checkpoints/note" in script.text
