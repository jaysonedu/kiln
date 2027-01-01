"""Show the latest training log written beside a saved adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kiln.history import load_run
from kiln.paths import CHECKPOINTS_DIR, REPO_ROOT
from kiln.train import adapter_exists

MAX_ROWS = 40


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _candidate_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    rows: list[Path] = []
    for child in root.iterdir():
        if child.is_dir() and adapter_exists(child) and (child / "train_summary.json").is_file():
            rows.append(child)
    rows.sort(key=lambda item: (item / "train_summary.json").stat().st_mtime, reverse=True)
    return rows


def resolve_run_dir(
    adapter_dir: str | Path | None = None,
    checkpoints_root: Path | None = None,
) -> Path:
    root = Path(checkpoints_root) if checkpoints_root is not None else CHECKPOINTS_DIR
    if adapter_dir:
        path = Path(adapter_dir)
        if not path.is_absolute():
            rooted = (root / path.name) if (root / path.name).is_dir() else path
            path = rooted if rooted.exists() else path
        if path.is_dir() and (path / "train_summary.json").is_file():
            return path
    latest = _candidate_dirs(root)
    if latest:
        return latest[0]
    raise FileNotFoundError("no training log yet. Run python -m kiln train first.")


def latest_run_log(
    adapter_dir: str | Path | None = None,
    checkpoints_root: Path | None = None,
) -> dict[str, Any]:
    path = resolve_run_dir(adapter_dir, checkpoints_root)
    run = load_run(path)
    history = run.get("loss_history") if isinstance(run.get("loss_history"), dict) else {}
    train_rows = list(history.get("train") or [])[-MAX_ROWS:]
    eval_rows = list(history.get("eval") or [])[-MAX_ROWS:]
    last_train = train_rows[-1] if train_rows else None
    last_eval = eval_rows[-1] if eval_rows else None
    return {
        "adapter_dir": _display_path(path),
        "adapter_id": path.name,
        "model_name": run.get("model_name"),
        "device": run.get("device"),
        "train_examples": run.get("train_examples"),
        "val_examples": run.get("val_examples"),
        "metrics": run.get("metrics"),
        "train": train_rows,
        "eval": eval_rows,
        "last_train": last_train,
        "last_eval": last_eval,
        "train_count": len(history.get("train") or []),
        "eval_count": len(history.get("eval") or []),
    }
