from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.generate import StubGenerator
from kiln.prompts import EVAL_PROMPTS, load_suite, reset_suite, save_suite
from kiln.serve import build_stub_app
from kiln.evaluate import evaluate_suite


def test_save_and_load_suite(tmp_path: Path) -> None:
    path = tmp_path / "suite.json"
    saved = save_suite(["What is LoRA?", "Explain what a hash map is."], path)
    assert saved == ["What is LoRA?", "Explain what a hash map is."]
    assert load_suite(path) == saved


def test_load_suite_falls_back_to_defaults(tmp_path: Path) -> None:
    assert load_suite(tmp_path / "missing.json") == list(EVAL_PROMPTS)


def test_save_suite_rejects_empty_and_too_many(tmp_path: Path) -> None:
    path = tmp_path / "suite.json"
    try:
        save_suite(["  "], path)
    except ValueError as exc:
        assert "at least one" in str(exc)
    else:
        raise AssertionError("expected empty suite to fail")
    try:
        save_suite([f"prompt {index}" for index in range(9)], path)
    except ValueError as exc:
        assert "at most" in str(exc)
    else:
        raise AssertionError("expected oversized suite to fail")


def test_suite_cli_edits_and_runs_with_stub(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import evaluate, prompts

    suite_path = tmp_path / "suite.json"
    metrics_path = tmp_path / "eval_metrics.json"
    report_path = tmp_path / "eval_report.md"
    monkeypatch.setattr(prompts, "DEFAULT_SUITE", suite_path)
    monkeypatch.setattr(evaluate, "DEFAULT_METRICS", metrics_path)
    monkeypatch.setattr(evaluate, "DEFAULT_SUITE_REPORT", report_path)
    from kiln import cli

    monkeypatch.setattr(cli, "DEFAULT_METRICS", metrics_path)
    monkeypatch.setattr(cli, "DEFAULT_SUITE_REPORT", report_path)
    monkeypatch.setattr(cli, "load_suite", lambda: load_suite(suite_path))
    monkeypatch.setattr(cli, "save_suite", lambda items: save_suite(items, suite_path))
    monkeypatch.setattr(cli, "reset_suite", lambda: reset_suite(suite_path))

    assert main(["suite"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 8
    assert main(["suite", "--prompt", "What is LoRA?", "--prompt", "What is a kiln?"]) == 0
    edited = json.loads(capsys.readouterr().out)
    assert edited["prompts"] == ["What is LoRA?", "What is a kiln?"]
    assert main(["suite", "--run", "--stub"]) == 0
    ran = json.loads(capsys.readouterr().out)
    assert ran["eval"]["count"] == 2
    assert metrics_path.is_file()
    assert main(["suite", "--reset"]) == 0
    reset = json.loads(capsys.readouterr().out)
    assert reset["count"] == 8


def test_evaluate_suite_scores_stub_generations(tmp_path: Path) -> None:
    metrics = evaluate_suite(
        StubGenerator(),
        ["What is LoRA?"],
        report_path=tmp_path / "report.md",
        metrics_path=tmp_path / "metrics.json",
        max_new_tokens=16,
        stop=(),
    )
    assert metrics["kind"] == "suite"
    assert metrics["generations"][0]["prompt"] == "What is LoRA?"
    assert metrics["adapter_text_metrics"]["completion_length"] > 0


def test_suite_endpoints_edit_and_run(tmp_path: Path, monkeypatch) -> None:
    from kiln import evaluate, prompts, serve

    suite_path = tmp_path / "suite.json"
    metrics_path = tmp_path / "eval_metrics.json"
    report_path = tmp_path / "eval_report.md"
    monkeypatch.setattr(prompts, "DEFAULT_SUITE", suite_path)
    monkeypatch.setattr(evaluate, "DEFAULT_METRICS", metrics_path)
    monkeypatch.setattr(evaluate, "DEFAULT_SUITE_REPORT", report_path)
    monkeypatch.setattr(serve, "DEFAULT_METRICS", metrics_path)
    monkeypatch.setattr(serve, "DEFAULT_SUITE_REPORT", report_path)
    monkeypatch.setattr(serve, "load_suite", lambda: load_suite(suite_path))
    monkeypatch.setattr(serve, "save_suite", lambda items: save_suite(items, suite_path))
    monkeypatch.setattr(serve, "reset_suite", lambda: reset_suite(suite_path))

    client = TestClient(build_stub_app())
    listed = client.get("/prompts")
    assert listed.status_code == 200
    assert listed.json()["count"] == 8
    saved = client.put("/prompts", json={"prompts": ["What is LoRA?", "What is a kiln?"]})
    assert saved.status_code == 200
    assert saved.json()["prompts"] == ["What is LoRA?", "What is a kiln?"]
    ran = client.post("/eval/run")
    assert ran.status_code == 200
    payload = ran.json()
    assert payload["count"] == 2
    snapshot = client.get("/eval")
    assert snapshot.status_code == 200
    reset = client.post("/prompts/reset")
    assert reset.status_code == 200
    assert reset.json()["count"] == 8
    empty = client.put("/prompts", json={"prompts": []})
    assert empty.status_code == 422


def test_index_exposes_suite_editor() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert "suite-text" in response.text
    assert "Save suite" in response.text
    assert "Run eval" in response.text
    script = client.get("/ui/app.js")
    assert 'method: "PUT"' in script.text
    assert "/eval/run" in script.text
