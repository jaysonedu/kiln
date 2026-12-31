from __future__ import annotations

import pytest

from kiln.data import format_example, load_jsonl, load_tokenizer, summarize_lengths, token_lengths
from kiln.paths import DEFAULT_INSTRUCTIONS


@pytest.mark.download
def test_tiny_gpt2_tokenizer_reports_lengths() -> None:
    tokenizer = load_tokenizer("sshleifer/tiny-gpt2")
    examples = load_jsonl(DEFAULT_INSTRUCTIONS)[:8]
    texts = [format_example(example) for example in examples]
    lengths = token_lengths(texts, tokenizer, max_length=256)
    stats = summarize_lengths(lengths, max_length=256)
    assert stats.count == 8
    assert stats.min_tokens > 0
    assert stats.max_tokens >= stats.min_tokens
