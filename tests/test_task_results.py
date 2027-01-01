from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln import serve
from kiln.task_results import RECORDED_RESULTS, load_task_results


def test_local_results_win_over_recorded(tmp_path: Path) -> None:
    local = tmp_path / "task_results.json"
    assert load_task_results(local)["source"] == "recorded"
    local.write_text(json.dumps({"systems": [], "cases": [], "target": "recipe"}))
    assert load_task_results(local)["source"] == "local"


@pytest.mark.parametrize("body", ["{", "[]", '{"systems": []}'])
def test_malformed_results_are_rejected(tmp_path: Path, body: str) -> None:
    local = tmp_path / "bad.json"
    local.write_text(body)
    with pytest.raises(ValueError):
        load_task_results(local)


def test_task_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "none.json"
    monkeypatch.setattr(serve, "load_task_results", lambda: load_task_results(missing, RECORDED_RESULTS))
    client = TestClient(serve.build_stub_app())
    task = client.get("/task").json()
    assert task["name"] == "home-commands" and task["leakage"]["ok"]
    results = client.get("/task/results").json()
    assert results["source"] == "recorded" and len(results["cases"]) == results["count"]
    monkeypatch.setattr(serve, "load_task_results", lambda: load_task_results(missing, missing))
    assert client.get("/task/results").status_code == 404
    missing.write_text("{")
    assert client.get("/task/results").status_code == 500


def test_workshop_loads_task_panel() -> None:
    client = TestClient(serve.build_stub_app())
    page = client.get("/").text
    assert 'id="task"' in page and "/ui/task.js" in page
    assert "/task/results" in client.get("/ui/task.js").text
