"""Correctness metrics for the focused command-parsing task."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kiln.task_data import DEVICES, FIELDS, LEVELS, ROOMS, TASK_DIR, TaskExample, load_split

ALLOWED = {"device": set(DEVICES), "room": set(ROOMS), "level": set(LEVELS)}
_PAIR = re.compile(r"^([a-z]+)\s*=\s*([a-z0-9]+)$")


def first_line(text: str) -> str:
    """The answer is the first non-empty line of a completion."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def parse_answer(text: str) -> tuple[dict[str, str], bool]:
    """Return recognized fields and whether the line is a well-formed answer.

    A well-formed answer names each field once with an allowed value.
    Field order, letter case, and spacing around separators do not matter.
    """
    found: dict[str, str] = {}
    valid = True
    for part in first_line(text).lower().split(";"):
        match = _PAIR.match(part.strip())
        if not match:
            valid = False
            continue
        name, value = match.groups()
        if name not in ALLOWED or name in found or value not in ALLOWED[name]:
            valid = False
            continue
        found[name] = value
    return found, valid and len(found) == len(FIELDS)


def score_answer(expected: Mapping[str, str], output: str) -> dict[str, Any]:
    found, valid = parse_answer(output)
    correct = {name: found.get(name) == expected[name] for name in FIELDS}
    return {
        "valid": valid,
        "exact": valid and all(correct.values()),
        "fields": correct,
        "parsed": found,
    }


def wilson_interval(hits: int, total: int, z: float = 1.96) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    rate = hits / total
    scale = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / scale
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def score_predictions(examples: Sequence[TaskExample], outputs: Mapping[str, str]) -> dict[str, Any]:
    """Score one output per example. Missing outputs count as wrong."""
    if not examples:
        raise ValueError("no examples to score")
    unknown = set(outputs) - {row.id for row in examples}
    if unknown:
        raise ValueError(f"predictions for unknown ids: {sorted(unknown)[:5]}")
    rows = []
    for row in examples:
        output = outputs.get(row.id, "")
        rows.append(
            {
                "id": row.id,
                "template": row.template,
                "instruction": row.instruction,
                "expected": row.response,
                "output": output,
                **score_answer(row.fields, output),
            }
        )
    total = len(rows)
    exact = sum(row["exact"] for row in rows)
    per_field = {name: round(sum(row["fields"][name] for row in rows) / total, 4) for name in FIELDS}
    templates: dict[str, list[bool]] = {}
    for row in rows:
        templates.setdefault(row["template"], []).append(row["exact"])
    return {
        "count": total,
        "missing": sum(row.id not in outputs for row in examples),
        "exact_count": exact,
        "exact_match": round(exact / total, 4),
        "exact_match_ci95": wilson_interval(exact, total),
        "valid_format": round(sum(row["valid"] for row in rows) / total, 4),
        "field_accuracy": round(sum(sum(row["fields"].values()) for row in rows) / (total * len(FIELDS)), 4),
        "per_field": per_field,
        "per_template": {name: round(sum(hits) / len(hits), 4) for name, hits in sorted(templates.items())},
        "rows": rows,
    }


def paired_comparison(before: Iterable[bool], after: Iterable[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on the examples where two systems disagree."""
    pairs = list(zip(before, after, strict=True))
    wins = sum(1 for old, new in pairs if new and not old)
    losses = sum(1 for old, new in pairs if old and not new)
    changed = wins + losses
    tail = sum(math.comb(changed, k) for k in range(min(wins, losses) + 1))
    p_value = min(1.0, 2 * tail / 2**changed) if changed else 1.0
    return {"wins": wins, "losses": losses, "ties": len(pairs) - changed, "p_value": float(f"{p_value:.3g}")}


def load_predictions(path: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not isinstance(record.get("output"), str):
            raise ValueError(f"{path}:{number}: expected string fields id and output")
        if record["id"] in outputs:
            raise ValueError(f"{path}:{number}: duplicate id {record['id']}")
        outputs[record["id"]] = record["output"]
    return outputs


def score_file(path: Path, split: str = "test", root: Path = TASK_DIR, rows: bool = False) -> dict[str, Any]:
    report = {"split": split, **score_predictions(load_split(split, root), load_predictions(path))}
    if not rows:
        report.pop("rows")
    return report
