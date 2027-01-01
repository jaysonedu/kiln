"""Evaluation prompt suite. Defaults stay constant so reports are comparable."""

from __future__ import annotations

import json
from pathlib import Path

from kiln.paths import ARTIFACTS_DIR

EVAL_PROMPTS: tuple[str, ...] = (
    "Explain what a hash map is.",
    "What is the difference between a process and a thread?",
    "What is LoRA?",
    "Why mask instruction tokens during supervised fine-tuning?",
    "Give a short explanation of attention.",
    "What is an HTTP health endpoint for?",
    "Explain temperature in text generation.",
    "Why might tiny-gpt2 repeat tokens?",
)

DEFAULT_SUITE = ARTIFACTS_DIR / "eval_suite.json"
MAX_SUITE = 8


def _suite_path(path: Path | None) -> Path:
    return DEFAULT_SUITE if path is None else path


def normalize_suite(prompts: list[str] | tuple[str, ...]) -> list[str]:
    cleaned: list[str] = []
    for item in prompts:
        text = str(item).strip()
        if not text:
            continue
        if text not in cleaned:
            cleaned.append(text)
    if not cleaned:
        raise ValueError("eval suite must contain at least one prompt")
    if len(cleaned) > MAX_SUITE:
        raise ValueError(f"eval suite can hold at most {MAX_SUITE} prompts")
    return cleaned


def load_suite(path: Path | None = None) -> list[str]:
    target = _suite_path(path)
    if not target.is_file():
        return list(EVAL_PROMPTS)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return list(EVAL_PROMPTS)
    if isinstance(payload, dict):
        payload = payload.get("prompts")
    if not isinstance(payload, list):
        return list(EVAL_PROMPTS)
    try:
        return normalize_suite([str(item) for item in payload])
    except ValueError:
        return list(EVAL_PROMPTS)


def save_suite(prompts: list[str] | tuple[str, ...], path: Path | None = None) -> list[str]:
    cleaned = normalize_suite(prompts)
    target = _suite_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"prompts": cleaned}, indent=2) + "\n", encoding="utf-8")
    return cleaned


def reset_suite(path: Path | None = None) -> list[str]:
    target = _suite_path(path)
    if target.is_file():
        target.unlink()
    return list(EVAL_PROMPTS)
