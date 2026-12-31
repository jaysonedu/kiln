from __future__ import annotations

import pytest

from kiln.cli import main
from kiln.templates import get_template, list_templates, render_template


def test_list_templates_includes_required_fields() -> None:
    templates = list_templates()
    ids = [item["id"] for item in templates]
    assert ids == ["explain-topic", "compare-terms", "short-definition", "why-question"]
    explain = get_template("explain-topic")
    assert explain["fields"] == ["topic"]
    assert "{topic}" in explain["body"]


def test_render_template_fills_fields() -> None:
    text = render_template("compare-terms", {"left": "a process", "right": "a thread"})
    assert text == "What is the difference between a process and a thread?"


def test_templates_cli_lists_and_renders(capsys) -> None:
    assert main(["templates"]) == 0
    listed = capsys.readouterr().out
    assert "explain-topic" in listed
    assert main(["templates", "--id", "short-definition", "--field", "term=LoRA"]) == 0
    rendered = capsys.readouterr().out
    assert "Give a short definition of LoRA." in rendered


def test_render_template_rejects_missing_and_unknown_fields() -> None:
    with pytest.raises(ValueError, match="missing field: topic"):
        render_template("explain-topic", {})
    with pytest.raises(ValueError, match="unknown field: extra"):
        render_template("explain-topic", {"topic": "LoRA", "extra": "nope"})
    with pytest.raises(KeyError):
        render_template("missing-template", {"topic": "LoRA"})
