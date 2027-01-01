"""FastAPI serving for health checks and streamed generation."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kiln.checkpoints import list_adapters, resolve_adapter
from kiln.notes import load_note, save_note
from kiln.generate import (
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_STOP,
    DEFAULT_TOP_P,
    GenerationRequest,
    Generator,
    StubGenerator,
    Variant,
)
from kiln.batch import MAX_BATCH, generate_batch
from kiln.compare import compare_prompts
from kiln.compare_generations import compare_generations
from kiln.decode_presets import delete_preset, get_preset, load_presets, save_preset
from kiln.data import load_jsonl
from kiln.evaluate import DEFAULT_METRICS, DEFAULT_SUITE_REPORT, evaluate_suite
from kiln.eval_cases import get_eval_case, list_eval_cases
from kiln.export import load_metrics, render_export
from kiln.firings import get_firing, load_firings, record_firing
from kiln.generation_export import export_generation
from kiln.inspect import inspect_examples
from kiln.preview import DEFAULT_PREVIEW_LIMIT, preview_dataset
from kiln.paths import CHECKPOINTS_DIR, DEFAULT_INSTRUCTIONS, REPO_ROOT
from kiln.prompts import load_suite, reset_suite, save_suite
from kiln.recent import remember_prompt
from kiln.run_log import latest_run_log
from kiln.search import search_prompts
from kiln.summary import build_run_summary
from kiln.task_data import describe_task
from kiln.task_results import load_task_results
from kiln.templates import list_templates, render_template
from kiln.variables import detect_slots, fill_prompt, load_variables, save_variables

UI_DIR = REPO_ROOT / "ui"


MAX_SERVE_LOG = 20


class ServeStats:
    def __init__(self) -> None:
        self.started_at = time.time()
        self.requests = 0
        self.errors = 0
        self.generate_calls = 0
        self.stream_calls = 0
        self.last_latency_ms: float | None = None
        self.last_request_id: str | None = None
        self.recent: list[dict[str, Any]] = []

    def record(
        self,
        *,
        request_id: str,
        prompt: str,
        variant: str,
        stream: bool,
        latency_ms: float,
        completion_tokens: int,
    ) -> dict[str, Any]:
        row = {
            "request_id": request_id,
            "prompt": prompt,
            "variant": variant,
            "stream": stream,
            "latency_ms": latency_ms,
            "completion_tokens": completion_tokens,
        }
        self.recent = [row, *self.recent][:MAX_SERVE_LOG]
        self.last_latency_ms = latency_ms
        self.last_request_id = request_id
        return row

    def snapshot(self) -> dict[str, Any]:
        return {
            "uptime_s": round(time.time() - self.started_at, 3),
            "requests": self.requests,
            "errors": self.errors,
            "generate_calls": self.generate_calls,
            "stream_calls": self.stream_calls,
            "last_latency_ms": self.last_latency_ms,
            "last_request_id": self.last_request_id,
        }


class TemplateRenderBody(BaseModel):
    id: str = Field(min_length=1)
    fields: dict[str, str] = Field(default_factory=dict)


class VariablesBody(BaseModel):
    values: dict[str, str] = Field(default_factory=dict)


class VariableFillBody(BaseModel):
    prompt: str = Field(min_length=1)
    values: dict[str, str] | None = None


class CheckpointLoadBody(BaseModel):
    id: str = Field(min_length=1)


class CheckpointNoteBody(BaseModel):
    id: str = Field(min_length=1)
    note: str = ""


class BatchBody(BaseModel):
    prompts: list[str] = Field(min_length=1, max_length=MAX_BATCH)
    variant: Literal["base", "adapter", "both"] = "both"
    max_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=0, le=200)
    top_p: float = Field(default=DEFAULT_TOP_P, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=DEFAULT_REPETITION_PENALTY, ge=0.1, le=2.5)
    stop: list[str] = Field(default_factory=lambda: list(DEFAULT_STOP))
    seed: int | None = Field(default=None, ge=0)
    no_repeat_ngram_size: int = Field(default=0, ge=0, le=8)
    min_tokens: int = Field(default=0, ge=0, le=256)


class SuiteBody(BaseModel):
    prompts: list[str] = Field(min_length=1, max_length=8)


class HistoryBody(BaseModel):
    prompt: str = Field(min_length=1)
    view: Literal["base", "adapter", "both"] = "both"
    base_text: str = ""
    adapter_text: str = ""
    request_id: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)


class TokenizeBody(BaseModel):
    prompt: str = Field(min_length=1)


class DecodePresetBody(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=40, ge=1, le=256)
    top_p: float = Field(default=DEFAULT_TOP_P, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=DEFAULT_REPETITION_PENALTY, ge=0.1, le=2.5)
    min_tokens: int = Field(default=0, ge=0, le=256)
    no_repeat_ngram_size: int = Field(default=0, ge=0, le=8)
    seed: int | None = Field(default=None, ge=0)
    stop: list[str] = Field(default_factory=lambda: list(DEFAULT_STOP))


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


def create_app(generator: Any | None = None, checkpoints_root: Path | None = None) -> FastAPI:
    app = FastAPI(title="kiln", version="0.1.0")
    app.state.generator = generator
    app.state.stats = ServeStats()
    app.state.checkpoints_root = Path(checkpoints_root) if checkpoints_root is not None else CHECKPOINTS_DIR

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        app.state.stats.requests += 1
        response = await call_next(request)
        if response.status_code >= 400:
            app.state.stats.errors += 1
        return response

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(UI_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        engine = _engine(app)
        payload = engine.health()
        payload["ready"] = True
        return payload

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        if app.state.generator is None:
            raise HTTPException(status_code=503, detail="generator is not loaded")
        return {"ready": True, "status": "ok"}

    @app.get("/serve/log")
    def serve_log() -> dict[str, Any]:
        rows = list(app.state.stats.recent)
        return {"count": len(rows), "requests": rows}

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        engine_loaded = app.state.generator is not None
        payload = app.state.stats.snapshot()
        payload["generator_loaded"] = engine_loaded
        if engine_loaded:
            health_payload = app.state.generator.health()
            payload["model_name"] = health_payload.get("model_name")
            payload["adapter_loaded"] = health_payload.get("adapter_loaded")
            payload["device"] = health_payload.get("device")
        return payload

    @app.get("/checkpoints")
    def checkpoints() -> dict[str, Any]:
        adapters = list_adapters(app.state.checkpoints_root)
        active = None
        if app.state.generator is not None:
            health_payload = app.state.generator.health()
            active = {
                "adapter_dir": health_payload.get("adapter_dir"),
                "adapter_loaded": health_payload.get("adapter_loaded"),
            }
        return {"count": len(adapters), "adapters": adapters, "active": active}

    @app.post("/checkpoints/load")
    def load_checkpoint(body: CheckpointLoadBody) -> dict[str, Any]:
        engine = _engine(app)
        try:
            path = resolve_adapter(body.id, app.state.checkpoints_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        setter = getattr(engine, "set_adapter", None)
        if setter is None:
            raise HTTPException(status_code=400, detail="generator cannot switch adapters")
        try:
            health_payload = setter(str(path))
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": body.id,
            "path": str(path),
            "adapter_loaded": health_payload.get("adapter_loaded"),
            "adapter_dir": health_payload.get("adapter_dir"),
            "model_name": health_payload.get("model_name"),
            "note": load_note(path),
        }

    @app.get("/checkpoints/note")
    def checkpoint_note(id: str = Query(min_length=1)) -> dict[str, Any]:
        try:
            path = resolve_adapter(id, app.state.checkpoints_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"id": id, "note": load_note(path)}

    @app.put("/checkpoints/note")
    def update_checkpoint_note(body: CheckpointNoteBody) -> dict[str, Any]:
        try:
            path = resolve_adapter(body.id, app.state.checkpoints_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            note = save_note(path, body.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": body.id, "note": note}

    @app.get("/prompts")
    def prompts() -> dict[str, Any]:
        suite = load_suite()
        return {"prompts": suite, "count": len(suite)}

    @app.put("/prompts")
    def update_prompts(body: SuiteBody) -> dict[str, Any]:
        try:
            suite = save_suite(body.prompts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"prompts": suite, "count": len(suite)}

    @app.post("/prompts/reset")
    def restore_prompts() -> dict[str, Any]:
        suite = reset_suite()
        return {"prompts": suite, "count": len(suite)}

    @app.get("/variables")
    def variables(prompt: str = Query(default="")) -> dict[str, Any]:
        values = load_variables()
        slots = detect_slots(prompt) if prompt else []
        return {"values": values, "slots": slots, "count": len(values)}

    @app.put("/variables")
    def update_variables(body: VariablesBody) -> dict[str, Any]:
        try:
            values = save_variables(body.values)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"values": values, "count": len(values)}

    @app.post("/variables/fill")
    def fill_variables(body: VariableFillBody) -> dict[str, Any]:
        try:
            return fill_prompt(body.prompt, body.values)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/templates")
    def templates() -> dict[str, Any]:
        return {"templates": list_templates()}

    @app.get("/search")
    def search(q: str = Query(default="")) -> dict[str, Any]:
        matches = search_prompts(q)
        return {"query": q, "count": len(matches), "matches": matches}

    @app.get("/history")
    def history() -> dict[str, Any]:
        rows = load_firings()
        return {"count": len(rows), "firings": rows}

    @app.get("/history/compare")
    def history_compare(
        left: str = Query(min_length=1),
        right: str = Query(min_length=1),
    ) -> dict[str, Any]:
        try:
            return compare_generations(left, right)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown firing: {exc.args[0]}") from exc

    @app.get("/history/{firing_id}/export")
    def history_export(
        firing_id: str,
        format: Literal["json", "md", "csv"] = Query(default="json"),
    ) -> Response:
        try:
            payload = export_generation(firing_id, format)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown firing: {exc.args[0]}") from exc
        media = {"json": "application/json", "md": "text/markdown", "csv": "text/csv"}[format]
        filename = f"kiln-generation-{firing_id}.{format}"
        return Response(
            content=payload["body"],
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/history/{firing_id}")
    def history_item(firing_id: str) -> dict[str, Any]:
        row = get_firing(firing_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown firing: {firing_id}")
        return row

    @app.post("/history")
    def save_history(body: HistoryBody) -> dict[str, Any]:
        try:
            return record_firing(
                prompt=body.prompt,
                view=body.view,
                base_text=body.base_text,
                adapter_text=body.adapter_text,
                request_id=body.request_id,
                settings=body.settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/templates/render")
    def render(body: TemplateRenderBody) -> dict[str, Any]:
        try:
            prompt = render_template(body.id, body.fields)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown template: {body.id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": body.id, "prompt": prompt, "fields": body.fields}

    @app.get("/dataset")
    def dataset() -> dict[str, Any]:
        report = inspect_examples(load_jsonl(DEFAULT_INSTRUCTIONS))
        report["input"] = "data/instructions.jsonl"
        report["card"] = "data/CARD.md"
        return report

    @app.get("/dataset/preview")
    def dataset_preview(limit: int = Query(default=DEFAULT_PREVIEW_LIMIT, ge=1, le=20)) -> dict[str, Any]:
        try:
            return preview_dataset(limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/train/log")
    def train_log() -> dict[str, Any]:
        adapter_dir = None
        if app.state.generator is not None:
            adapter_dir = app.state.generator.health().get("adapter_dir")
        try:
            return latest_run_log(adapter_dir=adapter_dir, checkpoints_root=app.state.checkpoints_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/task")
    def task() -> dict[str, Any]:
        try:
            return describe_task()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/task/results")
    def task_results() -> dict[str, Any]:
        try:
            return load_task_results()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/summary")
    def run_summary() -> dict[str, Any]:
        health_payload: dict[str, Any] = {}
        if app.state.generator is not None:
            health_payload = app.state.generator.health()
        serve_status = app.state.stats.snapshot()
        serve_status["ready"] = app.state.generator is not None
        serve_status["status"] = "ok" if app.state.generator is not None else "generator is not loaded"
        serve_status["generator_loaded"] = app.state.generator is not None
        serve_status["model_name"] = health_payload.get("model_name")
        serve_status["adapter_loaded"] = health_payload.get("adapter_loaded")
        serve_status["device"] = health_payload.get("device")
        return build_run_summary(
            adapter_dir=health_payload.get("adapter_dir"),
            adapter_loaded=health_payload.get("adapter_loaded"),
            model_name=health_payload.get("model_name"),
            serve=serve_status,
        )

    @app.get("/eval")
    def eval_snapshot() -> dict[str, Any]:
        if not DEFAULT_METRICS.is_file():
            raise HTTPException(
                status_code=404,
                detail="No eval metrics yet. Run python -m kiln evaluate first.",
            )
        payload = json.loads(DEFAULT_METRICS.read_text(encoding="utf-8"))
        return {
            "model_name": payload.get("model_name"),
            "base_val_loss": payload.get("base_val_loss"),
            "adapter_val_loss": payload.get("adapter_val_loss"),
            "delta_val_loss": payload.get("delta_val_loss"),
            "base_val_perplexity": payload.get("base_val_perplexity"),
            "adapter_val_perplexity": payload.get("adapter_val_perplexity"),
            "base_text_metrics": payload.get("base_text_metrics"),
            "adapter_text_metrics": payload.get("adapter_text_metrics"),
            "base_overlap_metrics": payload.get("base_overlap_metrics"),
            "adapter_overlap_metrics": payload.get("adapter_overlap_metrics"),
        }

    @app.post("/eval/run")
    def run_eval() -> dict[str, Any]:
        engine = _engine(app)
        try:
            metrics = evaluate_suite(
                engine,
                load_suite(),
                report_path=DEFAULT_SUITE_REPORT,
                metrics_path=DEFAULT_METRICS,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        app.state.stats.generate_calls += len(metrics.get("generations") or []) * 2
        return {
            "model_name": metrics.get("model_name"),
            "base_val_loss": metrics.get("base_val_loss"),
            "adapter_val_loss": metrics.get("adapter_val_loss"),
            "delta_val_loss": metrics.get("delta_val_loss"),
            "base_text_metrics": metrics.get("base_text_metrics"),
            "adapter_text_metrics": metrics.get("adapter_text_metrics"),
            "prompts": metrics.get("prompts"),
            "count": len(metrics.get("generations") or []),
        }

    @app.get("/eval/cases")
    def eval_cases() -> dict[str, Any]:
        try:
            cases = list_eval_cases()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="No eval metrics yet. Run python -m kiln evaluate first.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"count": len(cases), "cases": cases}

    @app.get("/eval/cases/{case_id}")
    def eval_case_detail(case_id: str) -> dict[str, Any]:
        try:
            case = get_eval_case(case_id)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="No eval metrics yet. Run python -m kiln evaluate first.",
            ) from exc
        if case is None:
            raise HTTPException(status_code=404, detail=f"unknown eval case: {case_id}")
        return case

    @app.get("/eval/export")
    def eval_export(format: Literal["json", "md", "csv"] = Query(default="json")) -> Response:
        try:
            metrics = load_metrics(DEFAULT_METRICS)
            body = render_export(metrics, format)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="No eval metrics yet. Run python -m kiln evaluate first.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        media = {"json": "application/json", "md": "text/markdown", "csv": "text/csv"}[format]
        filename = f"kiln-eval.{format}"
        return Response(
            content=body,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/compare")
    def compare_endpoint(body: BatchBody) -> dict[str, Any]:
        engine = _engine(app)
        try:
            report = compare_prompts(
                engine,
                body.prompts,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                repetition_penalty=body.repetition_penalty,
                stop=tuple(body.stop),
                seed=body.seed,
                no_repeat_ngram_size=body.no_repeat_ngram_size,
                min_tokens=body.min_tokens,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        app.state.stats.generate_calls += len(body.prompts) * 2
        return report

    @app.post("/generate/batch")
    def generate_batch_endpoint(body: BatchBody) -> dict[str, Any]:
        engine = _engine(app)
        try:
            rows = generate_batch(
                engine,
                body.prompts,
                variant=body.variant,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                repetition_penalty=body.repetition_penalty,
                stop=tuple(body.stop),
                seed=body.seed,
                no_repeat_ngram_size=body.no_repeat_ngram_size,
                min_tokens=body.min_tokens,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        app.state.stats.generate_calls += len(rows) * (2 if body.variant == "both" else 1)
        return {"count": len(rows), "variant": body.variant, "rows": rows}

    @app.get("/decode/presets")
    def decode_presets() -> dict[str, Any]:
        rows = load_presets()
        return {"count": len(rows), "presets": rows}

    @app.put("/decode/presets")
    def save_decode_preset(body: DecodePresetBody) -> dict[str, Any]:
        try:
            return save_preset(
                body.name,
                {
                    "temperature": body.temperature,
                    "max_tokens": body.max_tokens,
                    "top_p": body.top_p,
                    "repetition_penalty": body.repetition_penalty,
                    "min_tokens": body.min_tokens,
                    "no_repeat_ngram_size": body.no_repeat_ngram_size,
                    "seed": body.seed,
                    "stop": body.stop,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/decode/presets")
    def delete_decode_preset(name: str = Query(min_length=1)) -> dict[str, Any]:
        try:
            return delete_preset(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown preset: {exc.args[0]}") from exc

    @app.get("/decode/presets/{name}")
    def decode_preset(name: str) -> dict[str, Any]:
        try:
            row = get_preset(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown preset: {name}")
        return row

    @app.post("/tokenize")
    def tokenize_prompt(body: TokenizeBody) -> dict[str, Any]:
        engine = _engine(app)
        tokenizer = getattr(engine, "tokenize_prompt", None)
        try:
            if tokenizer is not None:
                return tokenizer(body.prompt)
            from kiln.tokenize_preview import preview_tokens

            return preview_tokens(body.prompt, tokenizer=getattr(engine, "tokenizer", None))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/generate")
    def generate(body: GenerateBody, response: Response):
        engine = _engine(app)
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        remember_prompt(body.prompt)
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
                app.state.stats.stream_calls += 1
                app.state.stats.generate_calls += 1
                stream = _timed_stream(
                    engine.stream(request),
                    app.state.stats,
                    request_id,
                    started,
                    prompt=body.prompt,
                    variant=body.variant,
                )
                return StreamingResponse(
                    stream,
                    media_type="text/plain; charset=utf-8",
                    headers={"X-Request-Id": request_id},
                )
            completer = getattr(engine, "complete", None)
            if completer is not None:
                result = completer(request)
                text = str(result["text"])
                stopped = bool(result.get("stopped"))
                stop_hit = result.get("stop_hit")
            else:
                text = engine.generate(request)
                stopped = False
                stop_hit = None
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        app.state.stats.generate_calls += 1
        app.state.stats.record(
            request_id=request_id,
            prompt=body.prompt,
            variant=body.variant,
            stream=False,
            latency_ms=latency_ms,
            completion_tokens=len(text.split()),
        )
        response.headers["X-Request-Id"] = request_id
        return {
            "prompt": body.prompt,
            "variant": body.variant,
            "text": text,
            "stopped": stopped,
            "stop_hit": stop_hit,
            "max_tokens": body.max_tokens,
            "temperature": body.temperature,
            "top_k": body.top_k,
            "top_p": body.top_p,
            "repetition_penalty": body.repetition_penalty,
            "stop": list(request.stop),
            "seed": request.seed,
            "no_repeat_ngram_size": request.no_repeat_ngram_size,
            "min_tokens": request.min_tokens,
            "request_id": request_id,
            "latency_ms": latency_ms,
            "completion_tokens": len(text.split()),
        }

    return app


def _timed_stream(
    pieces: Iterator[str],
    stats: ServeStats,
    request_id: str,
    started: float,
    prompt: str,
    variant: str,
) -> Iterator[str]:
    chunks: list[str] = []
    try:
        for piece in pieces:
            chunks.append(piece)
            yield piece
    finally:
        text = "".join(chunks)
        stats.record(
            request_id=request_id,
            prompt=prompt,
            variant=variant,
            stream=True,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            completion_tokens=len(text.split()),
        )


def _engine(app: FastAPI) -> Any:
    if app.state.generator is None:
        raise HTTPException(status_code=503, detail="generator is not loaded")
    return app.state.generator


def load_generator(model_name: str, adapter_dir: str | None) -> Generator:
    return Generator(model_name=model_name, adapter_dir=adapter_dir)


def build_stub_app(checkpoints_root: Path | None = None) -> FastAPI:
    return create_app(StubGenerator(), checkpoints_root=checkpoints_root)
