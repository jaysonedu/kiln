"""Compare two saved generations side by side."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kiln.firings import get_firing

SETTING_KEYS = (
    "temperature",
    "max_tokens",
    "top_p",
    "repetition_penalty",
    "min_tokens",
    "no_repeat_ngram_size",
    "seed",
    "stop",
)


def _snapshot(row: dict[str, Any]) -> dict[str, Any]:
    settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}
    return {
        "id": row.get("id"),
        "created_at": row.get("created_at"),
        "prompt": row.get("prompt") or "",
        "view": row.get("view") or "both",
        "base_text": row.get("base_text") or "",
        "adapter_text": row.get("adapter_text") or "",
        "request_id": row.get("request_id"),
        "settings": {key: settings.get(key) for key in SETTING_KEYS},
    }


def _setting_diffs(left: dict[str, Any], right: dict[str, Any]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for key in SETTING_KEYS:
        left_value = left["settings"].get(key)
        right_value = right["settings"].get(key)
        if left_value != right_value:
            diffs.append({"key": key, "left": left_value, "right": right_value})
    return diffs


def compare_generations(
    left_id: str,
    right_id: str,
    path: Path | None = None,
) -> dict[str, Any]:
    left_key = left_id.strip()
    right_key = right_id.strip()
    if not left_key or not right_key:
        raise ValueError("left and right firing ids are required")
    if left_key == right_key:
        raise ValueError("choose two different firings to compare")
    left_row = get_firing(left_key, path)
    right_row = get_firing(right_key, path)
    if left_row is None:
        raise KeyError(left_key)
    if right_row is None:
        raise KeyError(right_key)
    left = _snapshot(left_row)
    right = _snapshot(right_row)
    return {
        "left": left,
        "right": right,
        "same_prompt": left["prompt"] == right["prompt"],
        "same_view": left["view"] == right["view"],
        "same_base_text": left["base_text"] == right["base_text"],
        "same_adapter_text": left["adapter_text"] == right["adapter_text"],
        "setting_diffs": _setting_diffs(left, right),
    }
