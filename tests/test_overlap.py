from __future__ import annotations

import math

import pytest

from kiln.overlap import exact_match, lcs_f1, mean_overlap, perplexity, score_overlap, token_f1


def test_exact_match_ignores_case_and_extra_space() -> None:
    assert exact_match("A hash map.", "a  hash map.") == 1.0
    assert exact_match("A hash map.", "A hash set.") == 0.0


def test_token_f1_partial_overlap() -> None:
    score = token_f1("hash map stores keys", "hash map stores values")
    assert score == pytest.approx(0.75)
    assert token_f1("", "") == 1.0
    assert token_f1("hash", "") == 0.0


def test_lcs_f1_rewards_order() -> None:
    ordered = lcs_f1("a hash map stores keys", "a hash map stores keys")
    shuffled = lcs_f1("keys stores map hash a", "a hash map stores keys")
    assert ordered == pytest.approx(1.0)
    assert shuffled < ordered


def test_mean_overlap_averages_rows() -> None:
    rows = [
        {"base": score_overlap("same answer", "same answer")},
        {"base": score_overlap("other text", "same answer")},
    ]
    averaged = mean_overlap(rows, "base")
    assert averaged["exact_match"] == pytest.approx(0.5)
    assert averaged["token_f1"] < 1.0


def test_perplexity_is_exp_loss() -> None:
    assert perplexity(0.0) == pytest.approx(1.0)
    assert perplexity(math.log(4)) == pytest.approx(4.0)
