"""Assemble a run summary for the active adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.data import load_jsonl
from kiln.evaluate import DEFAULT_METRICS
from kiln.history import load_run
from kiln.inspect import inspect_examples
from kiln.notes import load_note
from kiln.paths import DEFAULT_INSTRUCTIONS, REPO_ROOT
from kiln.train import adapter_exists


def build_run_summary(
    *,
    adapter_dir: str | Path | None,
    adapter_loaded: bool | None = None,
    model_name: str | None = None,
    serve: dict[str, Any] | None = None,
    metrics_path: Path = DEFAULT_METRICS,
    instructions_path: Path = DEFAULT_INSTRUCTIONS,
) -> dict[str, Any]:
    data = inspect_examples(load_jsonl(instructions_path))
    data["input"] = "data/instructions.jsonl"
    data["card"] = "data/CARD.md"

    adapter_path = Path(adapter_dir) if adapter_dir else None
    train: dict[str, Any] | None = None
    if adapter_path is not None and adapter_exists(adapter_path):
        try:
            run = load_run(adapter_path)
        except FileNotFoundError:
            run = None
        if run is not None:
            config = run.get("config") if isinstance(run.get("config"), dict) else {}
            train = {
                "model_name": run.get("model_name") or model_name,
                "adapter_dir": _display_path(adapter_path),
                "train_examples": run.get("train_examples"),
                "val_examples": run.get("val_examples"),
                "device": run.get("device"),
                "metrics": run.get("metrics"),
                "settings": {
                    "lora_rank": config.get("lora_rank"),
                    "lora_alpha": config.get("lora_alpha"),
                    "learning_rate": config.get("learning_rate"),
                    "max_steps": config.get("max_steps"),
                    "batch_size": config.get("batch_size"),
                    "eval_steps": config.get("eval_steps"),
                    "seed": config.get("seed"),
                },
            }
            model_name = model_name or run.get("model_name")

    eval_snapshot = None
    if metrics_path.is_file():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        eval_snapshot = {
            "model_name": payload.get("model_name"),
            "adapter_dir": payload.get("adapter_dir"),
            "base_val_loss": payload.get("base_val_loss"),
            "adapter_val_loss": payload.get("adapter_val_loss"),
            "delta_val_loss": payload.get("delta_val_loss"),
            "adapter_val_perplexity": payload.get("adapter_val_perplexity"),
        }

    serve_status = serve or {
        "ready": False,
        "status": "not serving",
        "generator_loaded": False,
    }

    return {
        "adapter": {
            "path": _display_path(adapter_path) if adapter_path is not None else None,
            "loaded": bool(adapter_loaded) if adapter_loaded is not None else bool(adapter_path and adapter_exists(adapter_path)),
            "model_name": model_name,
            "note": load_note(adapter_path) if adapter_path is not None and adapter_exists(adapter_path) else "",
        },
        "data": {
            "count": data["count"],
            "unique_instructions": data["unique_instructions"],
            "response_median_words": data["response_words"]["median"],
            "ok": data["ok"],
            "input": data["input"],
            "card": data["card"],
        },
        "train": train,
        "eval": eval_snapshot,
        "serve": serve_status,
    }


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
