"""Export one saved generation, including prompt, decode settings, and output."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Literal

from kiln.compare_generations import SETTING_KEYS
from kiln.firings import get_firing

ExportFormat = Literal["json", "md", "csv"]
FORMATS: tuple[str, ...] = ("json", "md", "csv")


def snapshot_generation(firing_id: str, path: Path | None = None) -> dict[str, Any]:
    wanted = firing_id.strip()
    if not wanted:
        raise ValueError("firing id must be a non-empty string")
    row = get_firing(wanted, path)
    if row is None:
        raise KeyError(wanted)
    settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}
    return {
        "id": row.get("id"),
        "created_at": row.get("created_at"),
        "prompt": row.get("prompt") or "",
        "view": row.get("view") or "both",
        "request_id": row.get("request_id"),
        "settings": {key: settings.get(key) for key in SETTING_KEYS},
        "base_text": row.get("base_text") or "",
        "adapter_text": row.get("adapter_text") or "",
    }


def render_generation_export(snapshot: dict[str, Any], fmt: str) -> str:
    if fmt not in FORMATS:
        raise ValueError("format must be json, md, or csv")
    if fmt == "json":
        return json.dumps(snapshot, indent=2) + "\n"
    if fmt == "md":
        return _render_markdown(snapshot)
    return _render_csv(snapshot)


def export_generation(firing_id: str, fmt: str = "json", path: Path | None = None) -> dict[str, Any]:
    snapshot = snapshot_generation(firing_id, path)
    return {
        "id": snapshot["id"],
        "format": fmt if fmt in FORMATS else fmt,
        "snapshot": snapshot,
        "body": render_generation_export(snapshot, fmt),
    }


def write_generation_export(
    firing_id: str,
    fmt: str,
    output: Path,
    path: Path | None = None,
) -> dict[str, Any]:
    payload = export_generation(firing_id, fmt, path=path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload["body"], encoding="utf-8")
    payload["output"] = str(output)
    return payload


def _fmt_stop(stops: Any) -> str:
    if not stops:
        return "(none)"
    if isinstance(stops, str):
        return repr(stops)
    return ", ".join(repr(item) for item in stops)


def _render_markdown(snapshot: dict[str, Any]) -> str:
    settings = snapshot.get("settings") or {}
    lines = [
        "# kiln generation export",
        "",
        f"- Id: `{snapshot.get('id', '')}`",
        f"- Created: `{snapshot.get('created_at') or 'unknown'}`",
        f"- View: `{snapshot.get('view') or 'both'}`",
        f"- Request: `{snapshot.get('request_id') or 'n/a'}`",
        "",
        "## Prompt",
        "",
        str(snapshot.get("prompt") or ""),
        "",
        "## Decode settings",
        "",
        f"- Temperature: {settings.get('temperature', 'n/a')}",
        f"- Max tokens: {settings.get('max_tokens', 'n/a')}",
        f"- Top-p: {settings.get('top_p', 'n/a')}",
        f"- Repetition penalty: {settings.get('repetition_penalty', 'n/a')}",
        f"- Min tokens: {settings.get('min_tokens', 'n/a')}",
        f"- No-repeat n-gram: {settings.get('no_repeat_ngram_size', 'n/a')}",
        f"- Seed: {settings.get('seed') if settings.get('seed') is not None else 'none'}",
        f"- Stop: {_fmt_stop(settings.get('stop'))}",
        "",
        "## Base output",
        "",
        "```text",
        str(snapshot.get("base_text") or "(empty)"),
        "```",
        "",
        "## Adapter output",
        "",
        "```text",
        str(snapshot.get("adapter_text") or "(empty)"),
        "```",
        "",
    ]
    return "\n".join(lines)


def _render_csv(snapshot: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["section", "key", "value"])
    writer.writerow(["meta", "id", snapshot.get("id", "")])
    writer.writerow(["meta", "created_at", snapshot.get("created_at") or ""])
    writer.writerow(["meta", "view", snapshot.get("view") or ""])
    writer.writerow(["meta", "request_id", snapshot.get("request_id") or ""])
    writer.writerow(["prompt", "prompt", snapshot.get("prompt") or ""])
    settings = snapshot.get("settings") or {}
    for key in SETTING_KEYS:
        value = settings.get(key)
        if isinstance(value, list):
            value = json.dumps(value)
        writer.writerow(["settings", key, "" if value is None else value])
    writer.writerow(["output", "base_text", snapshot.get("base_text") or ""])
    writer.writerow(["output", "adapter_text", snapshot.get("adapter_text") or ""])
    return buffer.getvalue()
