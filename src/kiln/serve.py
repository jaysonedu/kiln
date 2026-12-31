"""FastAPI serving for health checks and streamed generation."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kiln.generate import (
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_STOP,
    DEFAULT_TOP_P,
    GenerationRequest,
    Generator,
    StubGenerator,
    Variant,
)
from kiln.paths import REPO_ROOT
from kiln.prompts import EVAL_PROMPTS

UI_DIR = REPO_ROOT / "ui"


class GenerateBody(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    variant: Variant = "adapter"
    stream: bool = False
    top_k: int = Field(default=50, ge=0, le=200)
    top_p: float = Field(default=DEFAULT_TOP_P, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=DEFAULT_REPETITION_PENALTY, ge=0.1, le=2.5)
    stop: list[str] = Field(default_factory=lambda: list(DEFAULT_STOP))
    seed: int | None = Field(default=None, ge=0)
    no_repeat_ngram_size: int = Field(default=0, ge=0, le=8)
    min_tokens: int = Field(default=0, ge=0, le=256)


def create_app(generator: Any | None = None) -> FastAPI:
    app = FastAPI(title="kiln", version="0.1.0")
    app.state.generator = generator

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(UI_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        engine = _engine(app)
        return engine.health()

    @app.get("/prompts")
    def prompts() -> dict[str, Any]:
        return {"prompts": list(EVAL_PROMPTS)}

    @app.post("/generate")
    def generate(body: GenerateBody):
        engine = _engine(app)
        request = GenerationRequest(
            prompt=body.prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            variant=body.variant,
            top_k=body.top_k,
            top_p=body.top_p,
            repetition_penalty=body.repetition_penalty,
            stop=tuple(body.stop),
            seed=body.seed,
            no_repeat_ngram_size=body.no_repeat_ngram_size,
            min_tokens=body.min_tokens,
        )
        try:
            if body.stream:
                return StreamingResponse(engine.stream(request), media_type="text/plain; charset=utf-8")
            text = engine.generate(request)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "prompt": body.prompt,
            "variant": body.variant,
            "text": text,
            "max_tokens": body.max_tokens,
            "temperature": body.temperature,
            "top_k": body.top_k,
            "top_p": body.top_p,
            "repetition_penalty": body.repetition_penalty,
            "stop": list(request.stop),
            "seed": request.seed,
            "no_repeat_ngram_size": request.no_repeat_ngram_size,
            "min_tokens": request.min_tokens,
        }

    return app


def _engine(app: FastAPI) -> Any:
    if app.state.generator is None:
        raise HTTPException(status_code=503, detail="generator is not loaded")
    return app.state.generator


def load_generator(model_name: str, adapter_dir: str | None) -> Generator:
    return Generator(model_name=model_name, adapter_dir=adapter_dir)


def build_stub_app() -> FastAPI:
    return create_app(StubGenerator())
