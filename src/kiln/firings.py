"""Persist workshop and CLI generations so a past firing can be reopened."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kiln.paths import ARTIFACTS_DIR

DEFAULT_FIRINGS = ARTIFACTS_DIR / "generation_history.json"
MAX_FIRINGS = 20
VIEWS = ("base", "adapter", "both")


def _history_path(path: Path | None) -> Path:
    return DEFAULT_FIRINGS if path is None else path


def load_firings(path: Path | None = None) -> list[dict[str, Any]]:
    path = _history_path(path)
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
        if isinstance(item, dict) and str(item.get("id") or "").strip() and str(item.get("prompt") or "").strip():
            rows.append(item)
    return rows[:MAX_FIRINGS]


def get_firing(firing_id: str, path: Path | None = None) -> dict[str, Any] | None:
    wanted = firing_id.strip()
    if not wanted:
        return None
    for item in load_firings(path):
        if str(item.get("id")) == wanted:
            return item
    return None


def record_firing(
    *,
    prompt: str,
    view: str = "both",
    base_text: str = "",
    adapter_text: str = "",
    request_id: str | None = None,
    settings: dict[str, Any] | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    path = _history_path(path)
    text = prompt.strip()
    if not text:
        raise ValueError("prompt must be a non-empty string")
    chamber = view.strip() or "both"
    if chamber not in VIEWS:
        raise ValueError("view must be base, adapter, or both")
    row = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "prompt": text,
        "view": chamber,
        "base_text": str(base_text or ""),
        "adapter_text": str(adapter_text or ""),
        "request_id": request_id,
        "settings": settings or {},
    }
    rows = [row, *[item for item in load_firings(path) if item.get("id") != row["id"]]]
    rows = rows[:MAX_FIRINGS]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return row
