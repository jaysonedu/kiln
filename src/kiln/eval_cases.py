"""Open one eval case and show the prompt, expected text, and model output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.data import load_jsonl
from kiln.evaluate import DEFAULT_METRICS
from kiln.paths import DEFAULT_INSTRUCTIONS


def _metrics_path(path: Path | None) -> Path:
    return DEFAULT_METRICS if path is None else path


def load_eval_metrics(path: Path | None = None) -> dict[str, Any]:
    metrics_path = _metrics_path(path)
    if not metrics_path.is_file():
        raise FileNotFoundError(f"no eval metrics at {metrics_path}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("eval metrics must be a JSON object")
    return payload


def gold_answers(instructions_path: Path | None = None) -> dict[str, dict[str, str]]:
    path = DEFAULT_INSTRUCTIONS if instructions_path is None else instructions_path
    answers: dict[str, dict[str, str]] = {}
    if not path.is_file():
        return answers
    for example in load_jsonl(path):
        key = example.instruction.strip()
        if key and key not in answers:
            answers[key] = {"id": example.id, "expected": example.response}
    return answers


def _case_from_generation(index: int, row: dict[str, Any], gold: dict[str, dict[str, str]]) -> dict[str, Any]:
    prompt = str(row.get("prompt") or "").strip()
    match = gold.get(prompt) or {}
    return {
        "id": f"suite-{index}",
        "source": "suite",
        "prompt": prompt,
        "expected": str(row.get("expected") or match.get("expected") or ""),
        "example_id": match.get("id"),
        "base": str(row.get("base") or ""),
        "adapter": str(row.get("adapter") or ""),
        "base_metrics": row.get("base_metrics"),
        "adapter_metrics": row.get("adapter_metrics"),
    }


def _case_from_heldout(row: dict[str, Any]) -> dict[str, Any]:
    example_id = str(row.get("id") or "").strip()
    prompt = str(row.get("instruction") or row.get("prompt") or "").strip()
    return {
        "id": example_id or prompt,
        "source": "heldout",
        "prompt": prompt,
        "expected": str(row.get("reference") or row.get("expected") or ""),
        "example_id": example_id or None,
        "base": str(row.get("base") or ""),
        "adapter": str(row.get("adapter") or ""),
        "base_overlap": row.get("base_overlap"),
        "adapter_overlap": row.get("adapter_overlap"),
    }


def list_eval_cases(
    metrics_path: Path | None = None,
    instructions_path: Path | None = None,
) -> list[dict[str, Any]]:
    metrics = load_eval_metrics(metrics_path)
    gold = gold_answers(instructions_path)
    cases: list[dict[str, Any]] = []
    heldout_prompts: set[str] = set()
    for row in metrics.get("heldout") or []:
        if not isinstance(row, dict):
            continue
        case = _case_from_heldout(row)
        if not case["id"] or not case["prompt"]:
            continue
        cases.append(case)
        heldout_prompts.add(case["prompt"])
    for index, row in enumerate(metrics.get("generations") or [], start=1):
        if not isinstance(row, dict):
            continue
        case = _case_from_generation(index, row, gold)
        if not case["prompt"] or case["prompt"] in heldout_prompts:
            continue
        cases.append(case)
    return cases


def get_eval_case(
    case_id: str,
    metrics_path: Path | None = None,
    instructions_path: Path | None = None,
) -> dict[str, Any] | None:
    wanted = case_id.strip()
    if not wanted:
        return None
    for case in list_eval_cases(metrics_path, instructions_path):
        if case["id"] == wanted:
            return case
    return None
