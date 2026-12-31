"""Reference-free text metrics for generated completions.

These scores do not download extra models. They only look at whitespace tokens
in the completion string.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence


def tokenize(text: str) -> list[str]:
    return text.split()


def distinct_n(tokens: Sequence[str], n: int) -> float:
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def distinct_1(text: str) -> float:
    return distinct_n(tokenize(text), 1)


def distinct_2(text: str) -> float:
    return distinct_n(tokenize(text), 2)


def repetition_rate(text: str) -> float:
    """Share of tokens that already appeared earlier in the completion."""
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    seen: set[str] = set()
    repeats = 0
    for token in tokens:
        if token in seen:
            repeats += 1
        else:
            seen.add(token)
    return repeats / len(tokens)


def completion_length(text: str) -> int:
    return len(tokenize(text))


def score_completion(text: str) -> dict[str, float | int]:
    cleaned = text.strip()
    return {
        "distinct_1": round(distinct_1(cleaned), 6),
        "distinct_2": round(distinct_2(cleaned), 6),
        "repetition_rate": round(repetition_rate(cleaned), 6),
        "completion_length": completion_length(cleaned),
    }


def mean_scores(rows: Iterable[dict[str, Any]], key: str) -> dict[str, float]:
    collected = [row[key] for row in rows]
    if not collected:
        raise ValueError("no scored completions")
    fields = ("distinct_1", "distinct_2", "repetition_rate", "completion_length")
    return {
        field: round(sum(float(item[field]) for item in collected) / len(collected), 6)
        for field in fields
    }
