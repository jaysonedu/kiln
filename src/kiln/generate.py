"""Text generation helpers for base and adapter variants."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Thread
from typing import Any, Iterator, Literal

from kiln.data import format_prompt, load_tokenizer
from kiln.modeling import load_causal_lm
from kiln.train import adapter_exists

Variant = Literal["base", "adapter"]


@dataclass
class GenerationRequest:
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.8
    variant: Variant = "adapter"
    top_k: int = 50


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
        self.adapter_loaded = bool(adapter_dir) and adapter_exists_path(adapter_dir)
        if self.adapter_loaded:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base, adapter_dir)
        else:
            self.model = base
        self.model.to(self.device)
        self.model.eval()
        self._torch = torch

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": self.model_name,
            "adapter_dir": self.adapter_dir,
            "adapter_loaded": self.adapter_loaded,
            "device": self.device,
        }

    def generate(self, request: GenerationRequest) -> str:
        pieces = list(self.stream(request))
        return "".join(pieces)

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        prompt = _normalize_prompt(request.prompt)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        do_sample = request.temperature > 0
        kwargs = dict(
            **encoded,
            max_new_tokens=max(1, request.max_tokens),
            do_sample=do_sample,
            temperature=max(request.temperature, 1e-5) if do_sample else None,
            top_k=request.top_k if do_sample else None,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )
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
        for token in streamer:
            yield token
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
            "adapter_loaded": True,
            "device": self.device,
        }

    def generate(self, request: GenerationRequest) -> str:
        return "".join(self.stream(request))

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        yield f"[{request.variant}] "
        yield request.prompt.strip()
        yield f" (t={request.temperature}, n={request.max_tokens})"
