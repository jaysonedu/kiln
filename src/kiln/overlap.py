"""Reference overlap scores for held-out instruction answers.

These use whitespace tokens only. They do not download extra models.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence


def tokenize(text: str) -> list[str]:
    return text.strip().split()


def normalize(text: str) -> str:
    return " ".join(tokenize(text)).casefold()


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize(prediction) == normalize(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def lcs_f1(prediction: str, reference: str) -> float:
    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    length = lcs_length(pred, ref)
    if length == 0:
        return 0.0
    precision = length / len(pred)
    recall = length / len(ref)
    return 2 * precision * recall / (precision + recall)


def score_overlap(prediction: str, reference: str) -> dict[str, float]:
    return {
        "exact_match": exact_match(prediction, reference),
        "token_f1": round(token_f1(prediction, reference), 6),
        "lcs_f1": round(lcs_f1(prediction, reference), 6),
    }


def mean_overlap(rows: Iterable[dict[str, Any]], key: str) -> dict[str, float]:
    collected = [row[key] for row in rows]
    if not collected:
        raise ValueError("no overlap scores")
    fields = ("exact_match", "token_f1", "lcs_f1")
    return {
        field: round(sum(float(item[field]) for item in collected) / len(collected), 6)
        for field in fields
    }


def perplexity(loss: float) -> float:
    import math

    return math.exp(loss)
