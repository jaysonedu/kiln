from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.compare_generations import compare_generations
from kiln.firings import get_firing, load_firings, record_firing
from kiln.serve import build_stub_app


def _save_pair(path: Path) -> tuple[dict, dict]:
    left = record_firing(
        prompt="What is LoRA?",
        view="both",
        base_text="base lora",
        adapter_text="adapter lora",
        settings={"temperature": 0.2, "max_tokens": 16, "top_p": 1.0, "stop": []},
        path=path,
    )
    right = record_firing(
        prompt="Explain what a hash map is.",
        view="adapter",
        adapter_text="adapter hash map",
        settings={"temperature": 0.7, "max_tokens": 40, "top_p": 0.9, "stop": ["### Instruction:"]},
        path=path,
    )
    return left, right


def test_compare_generations_reports_prompt_settings_and_output(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    left, right = _save_pair(path)
    report = compare_generations(left["id"], right["id"], path=path)
    assert report["same_prompt"] is False
    assert report["same_view"] is False
    assert report["same_base_text"] is False
    assert report["same_adapter_text"] is False
    assert report["left"]["prompt"] == "What is LoRA?"
    assert report["right"]["adapter_text"] == "adapter hash map"
    keys = {item["key"] for item in report["setting_diffs"]}
    assert "temperature" in keys
    assert "max_tokens" in keys
    assert "stop" in keys


def test_compare_generations_rejects_same_or_missing_ids(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    left, _right = _save_pair(path)
    try:
        compare_generations(left["id"], left["id"], path=path)
    except ValueError as exc:
        assert "different" in str(exc)
    else:
        raise AssertionError("expected same firing ids to fail")
    try:
        compare_generations(left["id"], "missing", path=path)
    except KeyError as exc:
        assert exc.args[0] == "missing"
    else:
        raise AssertionError("expected missing firing to fail")


def test_history_compare_endpoint(tmp_path: Path, monkeypatch) -> None:
    from kiln import compare_generations as compare_mod
    from kiln import firings, serve

    path = tmp_path / "history.json"
    monkeypatch.setattr(firings, "DEFAULT_FIRINGS", path)
    monkeypatch.setattr(serve, "load_firings", lambda: load_firings(path))
    monkeypatch.setattr(serve, "get_firing", lambda firing_id: get_firing(firing_id, path))
    monkeypatch.setattr(
        compare_mod,
        "get_firing",
        lambda firing_id, path=None: get_firing(firing_id, path or tmp_path / "history.json"),
    )
    monkeypatch.setattr(
        serve,
        "compare_generations",
        lambda left, right: compare_generations(left, right, path=path),
    )
    left, right = _save_pair(path)
    client = TestClient(build_stub_app())
    response = client.get(f"/history/compare?left={left['id']}&right={right['id']}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["left"]["prompt"] == "What is LoRA?"
    assert payload["right"]["prompt"] == "Explain what a hash map is."
    assert payload["left"]["settings"]["temperature"] == 0.2
    assert payload["right"]["base_text"] == ""
    same = client.get(f"/history/compare?left={left['id']}&right={left['id']}")
    assert same.status_code == 400
    missing = client.get(f"/history/compare?left={left['id']}&right=nope")
    assert missing.status_code == 404


def test_index_exposes_generation_compare() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "compare-left" in page.text
    assert "Compare generations" in page.text
    script = client.get("/ui/app.js")
    assert "/history/compare" in script.text


def test_history_cli_compares_two_firings(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import cli, firings

    path = tmp_path / "history.json"
    monkeypatch.setattr(firings, "DEFAULT_FIRINGS", path)
    monkeypatch.setattr(cli, "load_firings", lambda: load_firings(path))
    monkeypatch.setattr(cli, "get_firing", lambda firing_id: get_firing(firing_id, path))
    monkeypatch.setattr(cli, "compare_generations", lambda left, right: compare_generations(left, right, path=path))
    left, right = _save_pair(path)
    assert main(["history", "--left", left["id"], "--right", right["id"]]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["left"]["id"] == left["id"]
    assert report["right"]["id"] == right["id"]
    assert main(["history", "--left", left["id"]]) == 1
