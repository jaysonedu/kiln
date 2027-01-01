"""Fill named slots in a prompt and reuse the last values."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from kiln.paths import ARTIFACTS_DIR

DEFAULT_VARIABLES = ARTIFACTS_DIR / "prompt_variables.json"
SLOT_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")
MAX_SLOTS = 8
MAX_VALUE = 200


def _variables_path(path: Path | None) -> Path:
    return DEFAULT_VARIABLES if path is None else path


def detect_slots(prompt: str) -> list[str]:
    seen: list[str] = []
    for name in SLOT_RE.findall(prompt or ""):
        if name not in seen:
            seen.append(name)
    return seen


def normalize_values(values: dict[str, Any] | None) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    if not values:
        return cleaned
    if not isinstance(values, dict):
        raise ValueError("variables must be an object of name to value")
    for raw_name, raw_value in values.items():
        name = str(raw_name).strip()
        if not SLOT_RE.fullmatch("{" + name + "}"):
            raise ValueError(f"invalid variable name: {raw_name}")
        text = " ".join(str(raw_value).split())
        if not text:
            continue
        if len(text) > MAX_VALUE:
            raise ValueError(f"variable {name} must be at most {MAX_VALUE} characters")
        cleaned[name] = text
    if len(cleaned) > MAX_SLOTS:
        raise ValueError(f"at most {MAX_SLOTS} variables can be saved")
    return cleaned


def load_variables(path: Path | None = None) -> dict[str, str]:
    path = _variables_path(path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    try:
        return normalize_values(payload.get("values") if "values" in payload else payload)
    except ValueError:
        return {}


def save_variables(values: dict[str, Any] | None, path: Path | None = None) -> dict[str, str]:
    path = _variables_path(path)
    cleaned = normalize_values(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"values": cleaned}, indent=2) + "\n", encoding="utf-8")
    return cleaned


def fill_prompt(
    prompt: str,
    values: dict[str, Any] | None = None,
    *,
    remember: bool = True,
    path: Path | None = None,
) -> dict[str, Any]:
    text = str(prompt or "")
    slots = detect_slots(text)
    if len(slots) > MAX_SLOTS:
        raise ValueError(f"a prompt can hold at most {MAX_SLOTS} named slots")
    saved = load_variables(path)
    incoming = normalize_values(values) if values is not None else {}
    merged = dict(saved)
    merged.update(incoming)
    missing = [name for name in slots if not merged.get(name)]
    if missing:
        raise ValueError(f"missing variable: {missing[0]}")
    filled = text
    used: dict[str, str] = {}
    for name in slots:
        used[name] = merged[name]
        filled = filled.replace("{" + name + "}", merged[name])
    leftover = detect_slots(filled)
    if leftover:
        raise ValueError(f"unfilled variable: {leftover[0]}")
    if remember and incoming:
        remembered = dict(saved)
        remembered.update(incoming)
        save_variables(remembered, path)
    elif remember and used:
        remembered = dict(saved)
        remembered.update(used)
        save_variables(remembered, path)
    return {
        "prompt": text,
        "filled": filled,
        "slots": slots,
        "values": used,
        "saved": load_variables(path) if remember else saved,
    }
