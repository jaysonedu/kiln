"""Text generation helpers for base and adapter variants."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Thread
from typing import Any, Iterator, Literal, Sequence

from kiln.data import format_prompt, load_tokenizer
from kiln.modeling import load_causal_lm
from kiln.train import adapter_exists

Variant = Literal["base", "adapter"]

# Demo defaults: mild repetition penalty plus stops that cut a second instruction
# block or a blank line, which is where short GPT-2 loops often restart.
DEFAULT_REPETITION_PENALTY = 1.2
DEFAULT_TOP_P = 1.0
DEFAULT_STOP: tuple[str, ...] = ("### Instruction:", "\n\n")


def normalize_stop(stop: Sequence[str] | None) -> tuple[str, ...]:
    if stop is None:
        return DEFAULT_STOP
    return tuple(item for item in stop if item)


def match_stop(text: str, stops: Sequence[str]) -> tuple[str, str | None]:
    """Return text before the earliest stop sequence, and the sequence that hit."""
    cut = len(text)
    hit: str | None = None
    for stop in stops:
        if not stop:
            continue
        index = text.find(stop)
        if index != -1 and index < cut:
            cut = index
            hit = stop
    return text[:cut], hit


def cut_at_stop(text: str, stops: Sequence[str]) -> tuple[str, bool]:
    """Return text before the earliest stop sequence, and whether a stop hit."""
    trimmed, hit = match_stop(text, stops)
    return trimmed, hit is not None


def holdback_len(text: str, stops: Sequence[str]) -> int:
    """Chars to keep buffered because they may still grow into a stop sequence."""
    hold = 0
    for stop in stops:
        if not stop:
            continue
        max_check = min(len(text), len(stop) - 1)
        for size in range(max_check, 0, -1):
            if stop.startswith(text[-size:]):
                hold = max(hold, size)
                break
    return hold


@dataclass
class GenerationRequest:
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.8
    variant: Variant = "adapter"
    top_k: int = 50
    top_p: float = DEFAULT_TOP_P
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    stop: tuple[str, ...] = field(default_factory=lambda: DEFAULT_STOP)
    seed: int | None = None
    no_repeat_ngram_size: int = 0
    min_tokens: int = 0

    def __post_init__(self) -> None:
        self.stop = normalize_stop(self.stop)
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        if self.no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size must be >= 0")
        if self.min_tokens < 0:
            raise ValueError("min_tokens must be >= 0")
        if self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens must be <= max_tokens")
        if self.seed is not None and self.seed < 0:
            raise ValueError("seed must be >= 0")


class Generator:
    def __init__(
        self,
        model_name: str = "sshleifer/tiny-gpt2",
        adapter_dir: str | None = None,
        max_length: int = 128,
    ) -> None:
        import torch

        self.model_name = model_name
        self.adapter_dir = adapter_dir
        self.max_length = max_length
        self.device = "cpu"
        self.tokenizer = load_tokenizer(model_name)
        base = load_causal_lm(model_name)
        self._base = base
        self.adapter_loaded = False
        self.model = base
        self._torch = torch
        self.set_adapter(adapter_dir)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": self.model_name,
            "adapter_dir": self.adapter_dir,
            "adapter_loaded": self.adapter_loaded,
            "device": self.device,
        }

    def set_adapter(self, adapter_dir: str | None) -> dict[str, Any]:
        loaded = bool(adapter_dir) and adapter_exists_path(adapter_dir)
        self.adapter_dir = adapter_dir
        self.adapter_loaded = loaded
        if loaded:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self._base, adapter_dir)
        else:
            self.model = self._base
        self.model.to(self.device)
        self.model.eval()
        return self.health()

    def generate(self, request: GenerationRequest) -> str:
        return str(self.complete(request)["text"])

    def tokenize_prompt(self, prompt: str) -> dict[str, Any]:
        from kiln.tokenize_preview import preview_tokens

        return preview_tokens(prompt, tokenizer=self.tokenizer)

    def complete(self, request: GenerationRequest) -> dict[str, Any]:
        hit_box: list[str] = []
        text = "".join(self.stream(request, hit_box=hit_box))
        return {
            "text": text,
            "stopped": bool(hit_box),
            "stop_hit": hit_box[0] if hit_box else None,
        }

    def stream(self, request: GenerationRequest, hit_box: list[str] | None = None) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        prompt = _normalize_prompt(request.prompt)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        if request.seed is not None:
            self._torch.manual_seed(request.seed)
        do_sample = request.temperature > 0
        kwargs = dict(
            **encoded,
            max_new_tokens=max(1, request.max_tokens),
            min_new_tokens=request.min_tokens if request.min_tokens > 0 else None,
            do_sample=do_sample,
            temperature=max(request.temperature, 1e-5) if do_sample else None,
            top_k=request.top_k if do_sample else None,
            top_p=request.top_p if do_sample else None,
            repetition_penalty=request.repetition_penalty,
            no_repeat_ngram_size=request.no_repeat_ngram_size if request.no_repeat_ngram_size > 0 else None,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )
        if request.stop:
            kwargs["stop_strings"] = list(request.stop)
            kwargs["tokenizer"] = self.tokenizer
        kwargs = {key: value for key, value in kwargs.items() if value is not None}

        def _run() -> None:
            with self._torch.no_grad():
                if request.variant == "base" and self.adapter_loaded:
                    with self.model.disable_adapter():
                        self.model.generate(**kwargs)
                else:
                    if request.variant == "adapter" and not self.adapter_loaded:
                        raise RuntimeError("adapter variant requested but no adapter is loaded")
                    self.model.generate(**kwargs)

        thread = Thread(target=_run, daemon=True)
        thread.start()
        yield from _stream_with_stops(streamer, request.stop, hit_box)
        thread.join()


def adapter_exists_path(path: str) -> bool:
    from pathlib import Path

    return adapter_exists(Path(path))


def _normalize_prompt(prompt: str) -> str:
    text = prompt.strip()
    if not text:
        raise ValueError("prompt must be a non-empty string")
    if text.startswith("### Instruction:"):
        return text
    return format_prompt(text)


def _stream_with_stops(
    pieces: Iterator[str],
    stops: Sequence[str],
    hit_box: list[str] | None = None,
) -> Iterator[str]:
    if not stops:
        yield from pieces
        return
    emitted = 0
    assembled = ""
    for piece in pieces:
        assembled += piece
        cut, hit = match_stop(assembled, stops)
        visible = cut if hit else cut[: max(0, len(cut) - holdback_len(cut, stops))]
        if len(visible) > emitted:
            yield visible[emitted:]
            emitted = len(visible)
        if hit:
            if hit_box is not None:
                hit_box.append(hit)
            return
    cut, _ = match_stop(assembled, stops)
    if len(cut) > emitted:
        yield cut[emitted:]


class StubGenerator:
    """Deterministic stand-in for API tests that should not download weights."""

    def __init__(self) -> None:
        self.model_name = "stub"
        self.adapter_dir = "stub-adapter"
        self.adapter_loaded = True
        self.device = "cpu"

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": self.model_name,
            "adapter_dir": self.adapter_dir,
            "adapter_loaded": self.adapter_loaded,
            "device": self.device,
        }

    def set_adapter(self, adapter_dir: str | None) -> dict[str, Any]:
        self.adapter_dir = adapter_dir
        self.adapter_loaded = adapter_dir is not None
        return self.health()

    def generate(self, request: GenerationRequest) -> str:
        return str(self.complete(request)["text"])

    def tokenize_prompt(self, prompt: str) -> dict[str, Any]:
        from kiln.tokenize_preview import preview_tokens

        return preview_tokens(prompt, tokenizer=None)

    def complete(self, request: GenerationRequest) -> dict[str, Any]:
        hit_box: list[str] = []
        text = "".join(self.stream(request, hit_box=hit_box))
        return {
            "text": text,
            "stopped": bool(hit_box),
            "stop_hit": hit_box[0] if hit_box else None,
        }

    def stream(self, request: GenerationRequest, hit_box: list[str] | None = None) -> Iterator[str]:
        text = (
            f"[{request.variant}] {request.prompt.strip()} "
            f"(t={request.temperature}, n={request.max_tokens}, "
            f"top_p={request.top_p}, rp={request.repetition_penalty}, "
            f"seed={request.seed}, ngram={request.no_repeat_ngram_size}, min={request.min_tokens})"
        )
        if request.stop:
            text += request.stop[0] + " AFTER-STOP"
        yield from _stream_with_stops(iter([text]), request.stop, hit_box)
