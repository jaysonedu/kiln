from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.serve import build_stub_app
from kiln.variables import detect_slots, fill_prompt, load_variables, save_variables


def test_detect_fill_and_reuse_variables(tmp_path: Path) -> None:
    path = tmp_path / "prompt_variables.json"
    assert detect_slots("Explain {topic} for {audience}.") == ["topic", "audience"]
    saved = save_variables({"topic": "a hash map", "audience": "beginners"}, path=path)
    assert saved["topic"] == "a hash map"
    filled = fill_prompt("Explain {topic} for {audience}.", path=path)
    assert filled["filled"] == "Explain a hash map for beginners."
    reused = fill_prompt("Give a short definition of {topic}.", path=path)
    assert reused["filled"] == "Give a short definition of a hash map."
    assert load_variables(path)["audience"] == "beginners"


def test_fill_prompt_rejects_missing_slot(tmp_path: Path) -> None:
    path = tmp_path / "prompt_variables.json"
    try:
        fill_prompt("Explain {topic}.", {}, path=path)
    except ValueError as exc:
        assert "missing variable: topic" in str(exc)
    else:
        raise AssertionError("expected missing variable to fail")


def test_variable_endpoints(tmp_path: Path, monkeypatch) -> None:
    from kiln import serve, variables

    path = tmp_path / "prompt_variables.json"
    monkeypatch.setattr(variables, "DEFAULT_VARIABLES", path)
    monkeypatch.setattr(serve, "load_variables", lambda: load_variables(path))
    monkeypatch.setattr(serve, "save_variables", lambda values: save_variables(values, path=path))
    monkeypatch.setattr(
        serve,
        "fill_prompt",
        lambda prompt, values=None: fill_prompt(prompt, values, path=path),
    )
    client = TestClient(build_stub_app())
    empty = client.get("/variables")
    assert empty.status_code == 200
    assert empty.json()["values"] == {}
    saved = client.put("/variables", json={"values": {"topic": "LoRA"}})
    assert saved.status_code == 200
    assert saved.json()["values"]["topic"] == "LoRA"
    filled = client.post(
        "/variables/fill",
        json={"prompt": "What is {topic}?", "values": {"topic": "LoRA"}},
    )
    assert filled.status_code == 200
    assert filled.json()["filled"] == "What is LoRA?"
    reused = client.post("/variables/fill", json={"prompt": "Define {topic}."})
    assert reused.status_code == 200
    assert reused.json()["filled"] == "Define LoRA."
    missing = client.post("/variables/fill", json={"prompt": "Explain {audience}."})
    assert missing.status_code == 400


def test_index_exposes_prompt_variables() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "prompt-variables" in page.text
    assert "Fill named slots" in page.text
    script = client.get("/ui/app.js")
    assert "/variables/fill" in script.text
    assert "fillPromptVariables" in script.text


def test_variables_cli_saves_and_fills(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import cli, variables

    path = tmp_path / "prompt_variables.json"
    monkeypatch.setattr(variables, "DEFAULT_VARIABLES", path)
    monkeypatch.setattr(cli, "load_variables", lambda: load_variables(path))
    monkeypatch.setattr(cli, "save_variables", lambda values: save_variables(values, path=path))
    monkeypatch.setattr(cli, "fill_prompt", lambda prompt, values=None: fill_prompt(prompt, values, path=path))
    assert main(["variables", "--set", "topic=a hash map"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["values"]["topic"] == "a hash map"
    assert main(["variables", "--prompt", "Explain {topic}."]) == 0
    filled = json.loads(capsys.readouterr().out)
    assert filled["filled"] == "Explain a hash map."
    assert main(["variables"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["values"]["topic"] == "a hash map"
