"""Search saved prompt templates and recent prompts."""

from __future__ import annotations

from typing import Any

from kiln.recent import load_recent
from kiln.templates import list_templates


def search_prompts(query: str, recent: list[str] | None = None) -> list[dict[str, Any]]:
    needle = query.strip().casefold()
    saved = recent if recent is not None else load_recent()
    matches: list[dict[str, Any]] = []
    for template in list_templates():
        haystack = " ".join(
            [
                str(template["id"]),
                str(template["title"]),
                str(template["body"]),
                " ".join(str(field) for field in template["fields"]),
            ]
        ).casefold()
        if not needle or needle in haystack:
            matches.append(
                {
                    "kind": "template",
                    "id": template["id"],
                    "title": template["title"],
                    "prompt": template["body"],
                    "fields": template["fields"],
                }
            )
    for prompt in saved:
        if not needle or needle in prompt.casefold():
            matches.append(
                {
                    "kind": "recent",
                    "id": None,
                    "title": "Recent prompt",
                    "prompt": prompt,
                    "fields": [],
                }
            )
    return matches
