"""Show how a prompt is tokenized before generation."""

from __future__ import annotations

from typing import Any

from kiln.generate import _normalize_prompt

MAX_PROMPT_TOKENS = 256


def _token_pieces(tokenizer: Any, token_ids: list[int]) -> list[str]:
    converter = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(converter):
        pieces = converter(token_ids)
        if isinstance(pieces, str):
            return [pieces]
        return [str(piece) for piece in pieces]
    return [str(token_id) for token_id in token_ids]


def preview_tokens(prompt: str, tokenizer: Any | None = None) -> dict[str, Any]:
    text = _normalize_prompt(prompt)
    if tokenizer is None:
        tokens = text.split()
        return {
            "prompt": prompt.strip(),
            "formatted": text,
            "tokenizer": "whitespace",
            "token_count": len(tokens),
            "tokens": tokens,
            "token_ids": [],
        }
    encoded = tokenizer(text, add_special_tokens=True, truncation=False)
    token_ids = [int(item) for item in encoded["input_ids"]]
    if len(token_ids) > MAX_PROMPT_TOKENS:
        token_ids = token_ids[:MAX_PROMPT_TOKENS]
    tokens = _token_pieces(tokenizer, token_ids)
    name = getattr(tokenizer, "name_or_path", None) or tokenizer.__class__.__name__
    return {
        "prompt": prompt.strip(),
        "formatted": text,
        "tokenizer": str(name),
        "token_count": len(token_ids),
        "tokens": tokens,
        "token_ids": token_ids,
    }
