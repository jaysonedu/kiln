from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiln.cli import main
from kiln.task_data import TaskExample, load_split
from kiln.task_metrics import load_predictions, paired_comparison, score_answer, score_predictions, wilson_interval

GOLD = {"device": "light", "room": "office", "level": "40"}
ANSWER = "device=light; room=office; level=40"


def _row(index: int, template: str = "t1") -> TaskExample:
    return TaskExample(f"x{index}", "cmd", ANSWER, template, GOLD)


def test_exact_answer_ignores_case_order_and_later_lines() -> None:
    assert score_answer(GOLD, ANSWER)["exact"]
    assert score_answer(GOLD, "\nLevel=40;ROOM=office; device = light\nmore text")["exact"]


def test_wrong_value_keeps_format_and_partial_credit() -> None:
    score = score_answer(GOLD, "device=light; room=garage; level=40")
    assert score["valid"] and not score["exact"]
    assert score["fields"] == {"device": True, "room": False, "level": True}


@pytest.mark.parametrize(
    "output",
    ["", "Sure, done.", ANSWER + "; level=40", ANSWER + "; color=red", "device=light; room=office"],
)
def test_malformed_answers_are_never_exact(output: str) -> None:
    score = score_answer(GOLD, output)
    assert not score["valid"] and not score["exact"]


def test_aggregate_counts_missing_outputs_as_wrong() -> None:
    rows = [_row(1), _row(2, "t2")]
    report = score_predictions(rows, {"x1": ANSWER})
    assert report["missing"] == 1
    assert report["exact_match"] == 0.5
    assert report["field_accuracy"] == 0.5
    assert report["per_template"] == {"t1": 1.0, "t2": 0.0}
    with pytest.raises(ValueError, match="unknown ids"):
        score_predictions(rows, {"nope": ANSWER})


def test_interval_and_paired_test() -> None:
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    result = paired_comparison([False] * 10 + [True], [True] * 11)
    assert (result["wins"], result["losses"], result["ties"]) == (10, 0, 1)
    assert result["p_value"] == pytest.approx(2 / 1024, rel=1e-2)
    assert paired_comparison([True], [True])["p_value"] == 1.0


def test_task_score_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text("".join(json.dumps({"id": r.id, "output": r.response}) + "\n" for r in load_split("dev")))
    assert main(["task-score", "--predictions", str(path), "--split", "dev"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["exact_match"] == 1.0 and "rows" not in report
    path.write_text('{"id": "a", "output": ""}\n{"id": "a", "output": ""}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions(path)
    assert main(["task-score", "--predictions", str(path)]) == 1
