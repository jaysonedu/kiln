from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.firings import get_firing, load_firings, record_firing
from kiln.serve import build_stub_app


def test_record_firing_keeps_latest_and_reopens(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    first = record_firing(prompt="What is LoRA?", view="adapter", adapter_text="adapter text", path=path)
    second = record_firing(
        prompt="Explain what a hash map is.",
        view="both",
        base_text="base text",
        adapter_text="adapter text",
        request_id="abc123",
        settings={"temperature": 0.2, "max_tokens": 16},
        path=path,
    )
    rows = load_firings(path)
    assert [item["id"] for item in rows] == [second["id"], first["id"]]
    reopened = get_firing(second["id"], path)
    assert reopened is not None
    assert reopened["prompt"] == "Explain what a hash map is."
    assert reopened["base_text"] == "base text"
    assert reopened["adapter_text"] == "adapter text"
    assert reopened["settings"]["max_tokens"] == 16


def test_record_firing_rejects_empty_prompt(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    try:
        record_firing(prompt="  ", path=path)
    except ValueError as exc:
        assert "prompt" in str(exc)
    else:
        raise AssertionError("expected empty prompt to fail")


def test_history_cli_lists_and_reopens(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import firings

    path = tmp_path / "history.json"
    monkeypatch.setattr(firings, "DEFAULT_FIRINGS", path)
    from kiln import cli

    monkeypatch.setattr(cli, "load_firings", lambda: load_firings(path))
    monkeypatch.setattr(cli, "get_firing", lambda firing_id: get_firing(firing_id, path))
    row = record_firing(prompt="What is LoRA?", view="base", base_text="stored base", path=path)
    assert main(["history"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 1
    assert listed["firings"][0]["id"] == row["id"]
    assert main(["history", "--id", row["id"]]) == 0
    reopened = json.loads(capsys.readouterr().out)
    assert reopened["base_text"] == "stored base"
    assert main(["history", "--id", "missing"]) == 1


def test_history_cli_help_exits_cleanly() -> None:
    try:
        main(["history", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_history_endpoints_save_list_and_reopen(tmp_path: Path, monkeypatch) -> None:
    from kiln import firings, serve

    path = tmp_path / "history.json"
    monkeypatch.setattr(firings, "DEFAULT_FIRINGS", path)
    monkeypatch.setattr(serve, "load_firings", lambda: load_firings(path))
    monkeypatch.setattr(serve, "get_firing", lambda firing_id: get_firing(firing_id, path))
    monkeypatch.setattr(
        serve,
        "record_firing",
        lambda **kwargs: record_firing(path=path, **kwargs),
    )
    client = TestClient(build_stub_app())
    saved = client.post(
        "/history",
        json={
            "prompt": "Explain what a hash map is.",
            "view": "both",
            "base_text": "[base] hash map",
            "adapter_text": "[adapter] hash map",
            "request_id": "req-1",
            "settings": {"temperature": 0.7, "max_tokens": 40},
        },
    )
    assert saved.status_code == 200
    firing_id = saved.json()["id"]
    listed = client.get("/history")
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    reopened = client.get(f"/history/{firing_id}")
    assert reopened.status_code == 200
    payload = reopened.json()
    assert payload["prompt"] == "Explain what a hash map is."
    assert payload["base_text"] == "[base] hash map"
    assert payload["adapter_text"] == "[adapter] hash map"
    missing = client.get("/history/nope")
    assert missing.status_code == 404


def test_index_exposes_reopenable_history() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "history-status" in response.text
    assert "reopen the prompt" in response.text.lower()
    script = client.get("/ui/app.js")
    assert script.status_code == 200
    assert "/history" in script.text
    assert "reopenFiring" in script.text
