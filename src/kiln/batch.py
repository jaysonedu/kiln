"""Batch generation over a prompt list.

The loader and row builder stay independent of model downloads. Callers pass a
generator, including the stub used by unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from kiln.generate import GenerationRequest
from kiln.metrics import score_completion

BatchVariant = Literal["base", "adapter", "both"]
MAX_BATCH = 8


def load_prompts(path: Path) -> list[str]:
    prompts: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            prompt = str(payload.get("prompt") or payload.get("instruction") or "").strip()
        else:
            prompt = line
        if not prompt:
            raise ValueError(f"empty prompt on line {line_number}")
        prompts.append(prompt)
    if not prompts:
        raise ValueError("prompt file is empty")
    return prompts


def generate_batch(
    generator: Any,
    prompts: Sequence[str],
    *,
    variant: BatchVariant = "both",
    max_tokens: int = 64,
    temperature: float = 0.0,
    **decode: Any,
) -> list[dict[str, Any]]:
    if not prompts:
        raise ValueError("prompts must not be empty")
    if len(prompts) > MAX_BATCH:
        raise ValueError(f"batch is limited to {MAX_BATCH} prompts")
    variants: tuple[str, ...]
    if variant == "both":
        variants = ("base", "adapter")
    elif variant in {"base", "adapter"}:
        variants = (variant,)
    else:
        raise ValueError("variant must be base, adapter, or both")

    rows: list[dict[str, Any]] = []
    for prompt in prompts:
        text = prompt.strip()
        if not text:
            raise ValueError("prompt must be a non-empty string")
        row: dict[str, Any] = {"prompt": text}
        for item in variants:
            request = GenerationRequest(
                prompt=text,
                max_tokens=max_tokens,
                temperature=temperature,
                variant=item,  # type: ignore[arg-type]
                **decode,
            )
            completion = generator.generate(request)
            row[item] = completion
            row[f"{item}_metrics"] = score_completion(completion)
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
