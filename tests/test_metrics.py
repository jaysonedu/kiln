from __future__ import annotations

import pytest

from kiln.metrics import (
    completion_length,
    distinct_1,
    distinct_2,
    mean_scores,
    repetition_rate,
    score_completion,
)


def test_distinct_and_repetition_on_repeated_unigrams() -> None:
    text = "hash hash hash hash"
    assert distinct_1(text) == pytest.approx(0.25)
    assert distinct_2(text) == pytest.approx(1 / 3)
    assert repetition_rate(text) == pytest.approx(0.75)
    assert completion_length(text) == 4


def test_distinct_metrics_on_varied_sentence() -> None:
    text = "a hash map stores keys"
    scores = score_completion(text)
    assert scores["distinct_1"] == pytest.approx(1.0)
    assert scores["distinct_2"] == pytest.approx(1.0)
    assert scores["repetition_rate"] == pytest.approx(0.0)
    assert scores["completion_length"] == 5


def test_empty_completion_scores_are_zero() -> None:
    scores = score_completion("   ")
    assert scores["distinct_1"] == 0.0
    assert scores["distinct_2"] == 0.0
    assert scores["repetition_rate"] == 0.0
    assert scores["completion_length"] == 0


def test_single_token_has_no_bigrams() -> None:
    assert distinct_2("alone") == 0.0
    assert distinct_1("alone") == 1.0


def test_mean_scores_averages_base_rows() -> None:
    rows = [
        {"base": score_completion("loop loop loop"), "adapter": score_completion("short answer")},
        {"base": score_completion("same same"), "adapter": score_completion("another reply here")},
    ]
    averaged = mean_scores(rows, "base")
    assert averaged["completion_length"] == pytest.approx(2.5)
    assert averaged["distinct_1"] < 1.0
    assert averaged["repetition_rate"] > 0.0
