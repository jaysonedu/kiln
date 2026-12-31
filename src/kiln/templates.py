"""Named prompt templates with required fields.

Templates stay tokenizer-free so the CLI, API, and unit tests can render a
workshop prompt without loading a model.
"""

from __future__ import annotations

import re
from typing import Any

FIELD_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")

TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "id": "explain-topic",
        "title": "Explain a topic",
        "body": "Explain {topic} in plain language.",
        "fields": ("topic",),
    },
    {
        "id": "compare-terms",
        "title": "Compare two terms",
        "body": "What is the difference between {left} and {right}?",
        "fields": ("left", "right"),
    },
    {
        "id": "short-definition",
        "title": "Short definition",
        "body": "Give a short definition of {term}.",
        "fields": ("term",),
    },
    {
        "id": "why-question",
        "title": "Why question",
        "body": "Why {question}?",
        "fields": ("question",),
    },
)


def list_templates() -> list[dict[str, Any]]:
    return [
        {
            "id": item["id"],
            "title": item["title"],
            "body": item["body"],
            "fields": list(item["fields"]),
        }
        for item in TEMPLATES
    ]


def get_template(template_id: str) -> dict[str, Any]:
    for item in TEMPLATES:
        if item["id"] == template_id:
            return {
                "id": item["id"],
                "title": item["title"],
                "body": item["body"],
                "fields": list(item["fields"]),
            }
    raise KeyError(template_id)


def render_template(template_id: str, values: dict[str, str]) -> str:
    template = get_template(template_id)
    cleaned: dict[str, str] = {}
    for field in template["fields"]:
        raw = values.get(field)
        if raw is None or not str(raw).strip():
            raise ValueError(f"missing field: {field}")
        cleaned[field] = str(raw).strip()
    extra = sorted(set(values) - set(template["fields"]))
    if extra:
        raise ValueError(f"unknown field: {extra[0]}")
    rendered = template["body"].format(**cleaned)
    leftover = FIELD_RE.findall(rendered)
    if leftover:
        raise ValueError(f"unfilled field: {leftover[0]}")
    return rendered
