"""Export a local eval metrics snapshot as JSON, Markdown, or CSV."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Literal

from kiln.evaluate import DEFAULT_METRICS, _render_report

ExportFormat = Literal["json", "md", "csv"]
FORMATS: tuple[str, ...] = ("json", "md", "csv")


def load_metrics(path: Path = DEFAULT_METRICS) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"no eval metrics at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("eval metrics must be a JSON object")
    return payload


def render_export(metrics: dict[str, Any], fmt: str) -> str:
    if fmt not in FORMATS:
        raise ValueError("format must be json, md, or csv")
    if fmt == "json":
        return json.dumps(metrics, indent=2) + "\n"
    if fmt == "md":
        required = (
            "model_name",
            "adapter_dir",
            "val_examples",
            "base_val_loss",
            "adapter_val_loss",
            "delta_val_loss",
            "max_new_tokens",
            "temperature",
        )
        if metrics.get("generations") and all(key in metrics for key in required):
            return _render_report(metrics)
        return _render_summary(metrics)
    return _render_csv(metrics)


def write_export(metrics: dict[str, Any], fmt: str, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_export(metrics, fmt), encoding="utf-8")
    return output


def _render_summary(metrics: dict[str, Any]) -> str:
    lines = [
        "# kiln eval export",
        "",
        f"- Model: `{metrics.get('model_name', 'unknown')}`",
        f"- Base validation loss: {metrics.get('base_val_loss', 'n/a')}",
        f"- Adapter validation loss: {metrics.get('adapter_val_loss', 'n/a')}",
        f"- Adapter minus base: {metrics.get('delta_val_loss', 'n/a')}",
        "",
    ]
    generations = metrics.get("generations") or []
    if generations:
        lines.extend(["## Generations", ""])
        for index, row in enumerate(generations, start=1):
            lines.extend([f"### Prompt {index}", "", str(row.get("prompt", "")), ""])
    return "\n".join(lines) + "\n"


def _render_csv(metrics: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["section", "variant", "metric", "value"])
    for key in (
        "model_name",
        "base_val_loss",
        "adapter_val_loss",
        "delta_val_loss",
        "base_val_perplexity",
        "adapter_val_perplexity",
    ):
        if key in metrics:
            writer.writerow(["summary", "", key, metrics[key]])
    for variant in ("base", "adapter"):
        scores = metrics.get(f"{variant}_text_metrics") or {}
        for metric, value in scores.items():
            writer.writerow(["text", variant, metric, value])
        overlap = metrics.get(f"{variant}_overlap_metrics") or {}
        for metric, value in overlap.items():
            writer.writerow(["overlap", variant, metric, value])
    for index, row in enumerate(metrics.get("generations") or [], start=1):
        writer.writerow(["generation", "", "prompt", f"{index}: {row.get('prompt', '')}"])
        for variant in ("base", "adapter"):
            scores = row.get(f"{variant}_metrics") or {}
            writer.writerow(["generation", variant, "completion_length", scores.get("completion_length", "")])
    return buffer.getvalue()
