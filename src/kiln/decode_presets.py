"""Named decode presets for the workshop and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.generate import DEFAULT_REPETITION_PENALTY, DEFAULT_STOP, DEFAULT_TOP_P
from kiln.paths import ARTIFACTS_DIR

DEFAULT_PRESETS = ARTIFACTS_DIR / "decode_presets.json"
MAX_PRESETS = 12
MAX_NAME = 40

DEFAULT_SETTINGS: dict[str, Any] = {
    "temperature": 0.7,
    "max_tokens": 40,
    "top_p": DEFAULT_TOP_P,
    "repetition_penalty": DEFAULT_REPETITION_PENALTY,
    "min_tokens": 0,
    "no_repeat_ngram_size": 0,
    "seed": None,
    "stop": list(DEFAULT_STOP),
}


def _presets_path(path: Path | None) -> Path:
    return DEFAULT_PRESETS if path is None else path


def _normalize_name(name: str) -> str:
    text = " ".join(str(name).split())
    if not text:
        raise ValueError("preset name must be a non-empty string")
    if len(text) > MAX_NAME:
        raise ValueError(f"preset name must be at most {MAX_NAME} characters")
    return text


def normalize_settings(payload: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(DEFAULT_SETTINGS)
    if payload:
        raw.update({key: payload[key] for key in DEFAULT_SETTINGS if key in payload})
    temperature = float(raw["temperature"])
    max_tokens = int(raw["max_tokens"])
    top_p = float(raw["top_p"])
    repetition_penalty = float(raw["repetition_penalty"])
    min_tokens = int(raw["min_tokens"])
    no_repeat_ngram_size = int(raw["no_repeat_ngram_size"])
    seed = raw["seed"]
    if seed is not None and seed != "":
        seed = int(seed)
    else:
        seed = None
    stop = raw["stop"]
    if stop is None:
        stop_list = list(DEFAULT_STOP)
    elif isinstance(stop, str):
        stop_list = [stop] if stop else []
    elif isinstance(stop, list):
        stop_list = [str(item) for item in stop if str(item)]
    else:
        raise ValueError("stop must be a list of strings")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0 and 2")
    if not 1 <= max_tokens <= 256:
        raise ValueError("max_tokens must be between 1 and 256")
    if not 0.0 <= top_p <= 1.0:
        raise ValueError("top_p must be between 0 and 1")
    if not 0.1 <= repetition_penalty <= 2.5:
        raise ValueError("repetition_penalty must be between 0.1 and 2.5")
    if not 0 <= min_tokens <= 256:
        raise ValueError("min_tokens must be between 0 and 256")
    if min_tokens > max_tokens:
        raise ValueError("min_tokens must be <= max_tokens")
    if not 0 <= no_repeat_ngram_size <= 8:
        raise ValueError("no_repeat_ngram_size must be between 0 and 8")
    if seed is not None and seed < 0:
        raise ValueError("seed must be >= 0")
    return {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "min_tokens": min_tokens,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "seed": seed,
        "stop": stop_list,
    }


def load_presets(path: Path | None = None) -> list[dict[str, Any]]:
    path = _presets_path(path)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            name = _normalize_name(str(item.get("name") or ""))
            settings = normalize_settings(item.get("settings") if isinstance(item.get("settings"), dict) else item)
        except (TypeError, ValueError):
            continue
        rows.append({"name": name, "settings": settings})
    return rows[:MAX_PRESETS]


def get_preset(name: str, path: Path | None = None) -> dict[str, Any] | None:
    wanted = _normalize_name(name)
    for item in load_presets(path):
        if item["name"].casefold() == wanted.casefold():
            return item
    return None


def save_preset(name: str, settings: dict[str, Any] | None = None, path: Path | None = None) -> dict[str, Any]:
    path = _presets_path(path)
    row = {"name": _normalize_name(name), "settings": normalize_settings(settings)}
    existing = [item for item in load_presets(path) if item["name"].casefold() != row["name"].casefold()]
    rows = [row, *existing][:MAX_PRESETS]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return row


def delete_preset(name: str, path: Path | None = None) -> dict[str, Any]:
    path = _presets_path(path)
    wanted = _normalize_name(name)
    current = load_presets(path)
    rows = [item for item in current if item["name"].casefold() != wanted.casefold()]
    if len(rows) == len(current):
        raise KeyError(wanted)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return {"name": wanted, "deleted": True, "count": len(rows)}
