"""Extract and load training loss history written beside an adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HISTORY_NAME = "loss_history.json"
SUMMARY_NAME = "train_summary.json"


def extract_loss_history(log_history: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for row in log_history:
        step = row.get("step")
        if "eval_loss" in row:
            eval_rows.append({"step": step, "eval_loss": float(row["eval_loss"])})
            continue
        if "loss" in row:
            train_rows.append({"step": step, "loss": float(row["loss"])})
    return {"train": train_rows, "eval": eval_rows}


def write_loss_history(output_dir: Path, log_history: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    history = extract_loss_history(log_history)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / HISTORY_NAME).write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return history


def load_run(output_dir: Path) -> dict[str, Any]:
    summary_path = output_dir / SUMMARY_NAME
    if not summary_path.is_file():
        raise FileNotFoundError(f"No train summary in {output_dir}. Run python -m kiln train first.")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    history_path = output_dir / HISTORY_NAME
    if history_path.is_file():
        payload["loss_history"] = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        payload["loss_history"] = {"train": [], "eval": []}
    return payload
