from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.recent import load_recent, remember_prompt
from kiln.search import search_prompts
from kiln.serve import build_stub_app


def test_remember_prompt_keeps_latest_unique(tmp_path: Path) -> None:
    path = tmp_path / "recent.json"
    remember_prompt("What is LoRA?", path)
    remember_prompt("Explain what a hash map is.", path)
    remember_prompt("What is LoRA?", path)
    assert load_recent(path) == ["What is LoRA?", "Explain what a hash map is."]


def test_search_prompts_matches_templates_and_recent() -> None:
    matches = search_prompts("hash", recent=["Explain what a hash map is.", "What is LoRA?"])
    kinds = {(item["kind"], item["prompt"]) for item in matches}
    assert ("recent", "Explain what a hash map is.") in kinds
    assert all("lora" not in item["prompt"].casefold() or item["kind"] == "template" for item in matches)
    template_hits = search_prompts("explain-topic")
    assert template_hits[0]["id"] == "explain-topic"
    assert template_hits[0]["kind"] == "template"


def test_search_cli_lists_and_loads_a_match(capsys) -> None:
    assert main(["search", "--query", "explain-topic"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 1
    assert payload["matches"][0]["id"] == "explain-topic"
    assert main(["search", "--query", "explain-topic", "--load"]) == 0
    loaded = capsys.readouterr().out
    assert "Explain {topic} in plain language." in loaded
    assert main(["search", "--query", "no-such-prompt-xyz", "--load"]) == 1


def test_search_endpoint_and_recent_from_generate(tmp_path: Path, monkeypatch) -> None:
    from kiln import recent, search, serve

    path = tmp_path / "recent.json"
    monkeypatch.setattr(recent, "DEFAULT_RECENT", path)
    monkeypatch.setattr(search, "load_recent", lambda: load_recent(path))
    monkeypatch.setattr(serve, "remember_prompt", lambda prompt: remember_prompt(prompt, path))

    client = TestClient(build_stub_app())
    generated = client.post(
        "/generate",
        json={"prompt": "Explain what a hash map is.", "variant": "base", "stream": False, "stop": []},
    )
    assert generated.status_code == 200
    found = client.get("/search", params={"q": "hash map"})
    assert found.status_code == 200
    payload = found.json()
    prompts = [item["prompt"] for item in payload["matches"]]
    assert "Explain what a hash map is." in prompts
    templates = client.get("/search", params={"q": "compare"})
    ids = [item["id"] for item in templates.json()["matches"] if item["kind"] == "template"]
    assert "compare-terms" in ids


def test_index_exposes_prompt_search() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert "prompt-query" in response.text
    assert "Search templates and recent prompts" in response.text
    script = client.get("/ui/app.js")
    assert "/search?q=" in script.text
