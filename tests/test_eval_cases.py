from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.eval_cases import get_eval_case, list_eval_cases
from kiln.serve import build_stub_app


def _write_metrics(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "model_name": "stub",
                "generations": [
                    {
                        "prompt": "Explain what a hash map is.",
                        "base": "base hash map",
                        "adapter": "adapter hash map",
                    },
                    {
                        "prompt": "What is LoRA?",
                        "base": "base lora",
                        "adapter": "adapter lora",
                    },
                ],
                "heldout": [
                    {
                        "id": "kt-002",
                        "instruction": "What is the difference between a process and a thread?",
                        "reference": "A process has its own address space.",
                        "base": "base process",
                        "adapter": "adapter process",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_list_and_open_eval_case(tmp_path: Path) -> None:
    metrics = tmp_path / "eval_metrics.json"
    _write_metrics(metrics)
    cases = list_eval_cases(metrics)
    ids = [item["id"] for item in cases]
    assert "kt-002" in ids
    assert "suite-1" in ids
    heldout = get_eval_case("kt-002", metrics)
    assert heldout is not None
    assert heldout["prompt"] == "What is the difference between a process and a thread?"
    assert heldout["expected"] == "A process has its own address space."
    assert heldout["adapter"] == "adapter process"
    suite = get_eval_case("suite-1", metrics)
    assert suite is not None
    assert suite["prompt"] == "Explain what a hash map is."
    assert "hash map stores" in suite["expected"].lower() or suite["expected"]
    assert suite["base"] == "base hash map"
    lora = get_eval_case("suite-2", metrics)
    assert lora is not None
    assert lora["prompt"] == "What is LoRA?"
    assert "Low-Rank Adaptation" in lora["expected"]


def test_eval_case_endpoints(tmp_path: Path, monkeypatch) -> None:
    from kiln import eval_cases, serve

    metrics = tmp_path / "eval_metrics.json"
    _write_metrics(metrics)
    monkeypatch.setattr(serve, "DEFAULT_METRICS", metrics)
    monkeypatch.setattr(eval_cases, "DEFAULT_METRICS", metrics)
    monkeypatch.setattr(serve, "list_eval_cases", lambda: list_eval_cases(metrics))
    monkeypatch.setattr(serve, "get_eval_case", lambda case_id: get_eval_case(case_id, metrics))
    client = TestClient(build_stub_app())
    listed = client.get("/eval/cases")
    assert listed.status_code == 200
    payload = listed.json()
    assert payload["count"] >= 2
    opened = client.get("/eval/cases/kt-002")
    assert opened.status_code == 200
    detail = opened.json()
    assert detail["prompt"]
    assert detail["expected"]
    assert detail["base"] == "base process"
    assert detail["adapter"] == "adapter process"
    missing = client.get("/eval/cases/nope")
    assert missing.status_code == 404


def test_eval_cases_missing_metrics_is_404(tmp_path: Path, monkeypatch) -> None:
    from kiln import eval_cases, serve

    missing = tmp_path / "missing.json"
    monkeypatch.setattr(serve, "DEFAULT_METRICS", missing)
    monkeypatch.setattr(eval_cases, "DEFAULT_METRICS", missing)
    monkeypatch.setattr(serve, "list_eval_cases", lambda: list_eval_cases(missing))
    client = TestClient(build_stub_app())
    response = client.get("/eval/cases")
    assert response.status_code == 404


def test_index_exposes_eval_case_detail() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "eval-case-list" in page.text
    assert "Eval case detail" in page.text
    script = client.get("/ui/app.js")
    assert "/eval/cases" in script.text
    assert "openEvalCase" in script.text


def test_cases_cli_lists_and_opens(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import cli, eval_cases

    metrics = tmp_path / "eval_metrics.json"
    _write_metrics(metrics)
    monkeypatch.setattr(eval_cases, "DEFAULT_METRICS", metrics)
    monkeypatch.setattr(cli, "list_eval_cases", lambda: list_eval_cases(metrics))
    monkeypatch.setattr(cli, "get_eval_case", lambda case_id: get_eval_case(case_id, metrics))
    assert main(["cases"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] >= 2
    assert main(["cases", "--id", "suite-1"]) == 0
    opened = json.loads(capsys.readouterr().out)
    assert opened["prompt"] == "Explain what a hash map is."
    assert opened["base"] == "base hash map"
    assert main(["cases", "--id", "missing"]) == 1
