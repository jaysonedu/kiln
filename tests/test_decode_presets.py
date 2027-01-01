from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.decode_presets import delete_preset, get_preset, load_presets, save_preset
from kiln.serve import build_stub_app


def test_save_load_and_delete_preset(tmp_path: Path) -> None:
    path = tmp_path / "decode_presets.json"
    saved = save_preset(
        "greedy demo",
        {"temperature": 0.0, "max_tokens": 24, "top_p": 1.0, "repetition_penalty": 1.2, "stop": []},
        path=path,
    )
    assert saved["name"] == "greedy demo"
    assert saved["settings"]["temperature"] == 0.0
    loaded = get_preset("Greedy Demo", path=path)
    assert loaded is not None
    assert loaded["settings"]["max_tokens"] == 24
    rows = load_presets(path)
    assert len(rows) == 1
    deleted = delete_preset("greedy demo", path=path)
    assert deleted["deleted"] is True
    assert load_presets(path) == []


def test_save_preset_rejects_bad_settings(tmp_path: Path) -> None:
    path = tmp_path / "decode_presets.json"
    try:
        save_preset("bad", {"temperature": 9}, path=path)
    except ValueError as exc:
        assert "temperature" in str(exc)
    else:
        raise AssertionError("expected invalid temperature to fail")
    try:
        save_preset("  ", {"temperature": 0.2}, path=path)
    except ValueError as exc:
        assert "name" in str(exc)
    else:
        raise AssertionError("expected empty name to fail")


def test_decode_preset_endpoints(tmp_path: Path, monkeypatch) -> None:
    from kiln import decode_presets, serve

    path = tmp_path / "decode_presets.json"
    monkeypatch.setattr(decode_presets, "DEFAULT_PRESETS", path)
    monkeypatch.setattr(serve, "load_presets", lambda: load_presets(path))
    monkeypatch.setattr(serve, "save_preset", lambda name, settings: save_preset(name, settings, path=path))
    monkeypatch.setattr(serve, "delete_preset", lambda name: delete_preset(name, path=path))
    monkeypatch.setattr(serve, "get_preset", lambda name: get_preset(name, path=path))
    client = TestClient(build_stub_app())
    empty = client.get("/decode/presets")
    assert empty.status_code == 200
    assert empty.json()["count"] == 0
    saved = client.put(
        "/decode/presets",
        json={"name": "workshop", "temperature": 0.4, "max_tokens": 32, "stop": ["### Instruction:"]},
    )
    assert saved.status_code == 200
    assert saved.json()["settings"]["temperature"] == 0.4
    listed = client.get("/decode/presets").json()
    assert listed["count"] == 1
    fetched = client.get("/decode/presets/workshop")
    assert fetched.status_code == 200
    assert fetched.json()["settings"]["max_tokens"] == 32
    missing = client.get("/decode/presets/nope")
    assert missing.status_code == 404
    deleted = client.delete("/decode/presets?name=workshop")
    assert deleted.status_code == 200
    assert client.get("/decode/presets").json()["count"] == 0


def test_index_exposes_decode_presets() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "save-preset" in page.text
    assert "Decode preset" in page.text
    script = client.get("/ui/app.js")
    assert "/decode/presets" in script.text


def test_presets_cli_round_trip(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import cli, decode_presets

    path = tmp_path / "decode_presets.json"
    monkeypatch.setattr(decode_presets, "DEFAULT_PRESETS", path)
    monkeypatch.setattr(cli, "load_presets", lambda: load_presets(path))
    monkeypatch.setattr(cli, "save_preset", lambda name, settings: save_preset(name, settings, path=path))
    monkeypatch.setattr(cli, "get_preset", lambda name: get_preset(name, path=path))
    monkeypatch.setattr(cli, "delete_preset", lambda name: delete_preset(name, path=path))
    assert main(["presets", "--save", "cli-demo", "--temperature", "0", "--max-tokens", "16", "--no-stop"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["name"] == "cli-demo"
    assert saved["settings"]["stop"] == []
    assert main(["presets", "--load", "cli-demo"]) == 0
    loaded = json.loads(capsys.readouterr().out)
    assert loaded["settings"]["max_tokens"] == 16
    assert main(["presets"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 1
    assert main(["presets", "--delete", "cli-demo"]) == 0
    assert main(["presets", "--load", "cli-demo"]) == 1
