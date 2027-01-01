"""List and resolve saved LoRA adapters under the checkpoints directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.notes import load_note
from kiln.paths import CHECKPOINTS_DIR, REPO_ROOT
from kiln.train import adapter_exists


def list_adapters(root: Path | None = None) -> list[dict[str, Any]]:
    directory = Path(root) if root is not None else CHECKPOINTS_DIR
    if not directory.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for child in sorted(directory.iterdir(), key=lambda item: item.name):
        if not child.is_dir() or not adapter_exists(child):
            continue
        summary_path = child / "train_summary.json"
        model_name = None
        if summary_path.is_file():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
            if isinstance(payload, dict):
                model_name = payload.get("model_name")
        rows.append(
            {
                "id": child.name,
                "path": _display_path(child),
                "model_name": model_name,
                "has_summary": summary_path.is_file(),
                "note": load_note(child),
            }
        )
    return rows


def resolve_adapter(adapter_id: str, root: Path | None = None) -> Path:
    directory = (Path(root) if root is not None else CHECKPOINTS_DIR).resolve()
    raw = adapter_id.strip()
    if not raw:
        raise ValueError("adapter id is empty")
    candidate = Path(raw)
    if candidate.is_absolute():
        path = candidate.resolve()
    elif any(sep in raw for sep in ("/", "\\")):
        path = (REPO_ROOT / candidate).resolve()
    else:
        path = (directory / raw).resolve()
    try:
        path.relative_to(directory)
    except ValueError as exc:
        raise ValueError("adapter must live under checkpoints/") from exc
    if not adapter_exists(path):
        raise FileNotFoundError(f"No adapter found in {path}. Run python -m kiln train first.")
    return path


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
