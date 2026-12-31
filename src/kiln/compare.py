"""Compare base and adapter completions with reference-free text metrics.

A prompt goes to the adapter when its repetition rate is lower. A repetition
tie goes to the higher distinct-1. Equal scores are a tie. These scores do not
download extra models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from kiln.batch import generate_batch
from kiln.metrics import score_completion


def _metrics(row: dict[str, Any], variant: str) -> dict[str, Any]:
    existing = row.get(f"{variant}_metrics")
    if isinstance(existing, dict) and "repetition_rate" in existing and "distinct_1" in existing:
        return existing
    text = str(row.get(variant) or "")
    return score_completion(text)


def winner_for(base_metrics: dict[str, Any], adapter_metrics: dict[str, Any]) -> str:
    base_rep = float(base_metrics["repetition_rate"])
    adapter_rep = float(adapter_metrics["repetition_rate"])
    if adapter_rep < base_rep:
        return "adapter"
    if base_rep < adapter_rep:
        return "base"
    base_distinct = float(base_metrics["distinct_1"])
    adapter_distinct = float(adapter_metrics["distinct_1"])
    if adapter_distinct > base_distinct:
        return "adapter"
    if base_distinct > adapter_distinct:
        return "base"
    return "tie"


def compare_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("compare needs at least one row")
    compared: list[dict[str, Any]] = []
    wins = {"base": 0, "adapter": 0, "tie": 0}
    for row in rows:
        prompt = str(row.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("each row needs a prompt")
        if "base" not in row or "adapter" not in row:
            raise ValueError("each row needs base and adapter completions")
        base_metrics = _metrics(row, "base")
        adapter_metrics = _metrics(row, "adapter")
        winner = winner_for(base_metrics, adapter_metrics)
        wins[winner] += 1
        compared.append(
            {
                "prompt": prompt,
                "base": row["base"],
                "adapter": row["adapter"],
                "base_metrics": base_metrics,
                "adapter_metrics": adapter_metrics,
                "winner": winner,
            }
        )
    return {"count": len(compared), "wins": wins, "rows": compared}


def compare_prompts(generator: Any, prompts: Sequence[str], **decode: Any) -> dict[str, Any]:
    rows = generate_batch(generator, prompts, variant="both", **decode)
    return compare_rows(rows)


def load_batch_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"line {line_number} is not an object")
        rows.append(payload)
    if not rows:
        raise ValueError("batch file is empty")
    return rows
