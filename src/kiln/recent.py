"""Remember recent workshop and API prompts for search."""

from __future__ import annotations

import json
from pathlib import Path

from kiln.paths import ARTIFACTS_DIR

DEFAULT_RECENT = ARTIFACTS_DIR / "recent_prompts.json"
MAX_RECENT = 20


def load_recent(path: Path = DEFAULT_RECENT) -> list[str]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    prompts: list[str] = []
    for item in payload:
        text = str(item).strip()
        if text and text not in prompts:
            prompts.append(text)
    return prompts[:MAX_RECENT]


def remember_prompt(prompt: str, path: Path = DEFAULT_RECENT) -> list[str]:
    text = prompt.strip()
    if not text:
        raise ValueError("prompt must be a non-empty string")
    prompts = [text, *[item for item in load_recent(path) if item != text]]
    prompts = prompts[:MAX_RECENT]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
    return prompts
