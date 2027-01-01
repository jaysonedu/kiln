"""Focused task description and benchmark results for the workshop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.paths import REPO_ROOT
from kiln.task_bench import DEFAULT_RESULTS

RECORDED_RESULTS = REPO_ROOT / "docs" / "results" / "home-commands.json"


def load_task_results(local: Path = DEFAULT_RESULTS, recorded: Path = RECORDED_RESULTS) -> dict[str, Any]:
    """Prefer a local task-bench run, then fall back to the recorded one."""
    for source, path in (("local", local), ("recorded", recorded)):
        if not path.is_file():
            continue
        try:
            results = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} is not valid JSON") from exc
        if not isinstance(results, dict) or not all(key in results for key in ("systems", "cases", "target")):
            raise ValueError(f"{path.name} is not a task-bench result")
        return {"source": source, **results}
    raise FileNotFoundError("No task results. Run python -m kiln task-bench --train.")


