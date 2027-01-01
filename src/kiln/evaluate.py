"""Compare base and adapter validation loss and side-by-side generations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.config import TrainConfig
from kiln.data import load_jsonl
from kiln.generate import (
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_STOP,
    DEFAULT_TOP_P,
    GenerationRequest,
    Generator,
)
from kiln.metrics import mean_scores, score_completion
from kiln.overlap import mean_overlap, perplexity, score_overlap
from kiln.paths import ARTIFACTS_DIR, REPO_ROOT
from kiln.prompts import load_suite
from kiln.train import InstructionDataset, adapter_exists, ensure_splits, pad_batch

DEFAULT_REPORT = ARTIFACTS_DIR / "eval_report.md"
DEFAULT_SUITE_REPORT = ARTIFACTS_DIR / "eval_suite_report.md"
DEFAULT_METRICS = ARTIFACTS_DIR / "eval_metrics.json"


def mean_loss(model: Any, dataset: InstructionDataset, pad_token_id: int, batch_size: int = 4) -> float:
    import torch

    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            features = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
            batch = pad_batch(features, pad_token_id)
            outputs = model(**batch)
            batch_size_actual = batch["input_ids"].size(0)
            total += float(outputs.loss.item()) * batch_size_actual
            count += batch_size_actual
    if count == 0:
        raise ValueError("validation set is empty")
    return total / count


def evaluate_config(
    config: TrainConfig,
    report_path: Path = DEFAULT_REPORT,
    metrics_path: Path = DEFAULT_METRICS,
    max_new_tokens: int = 48,
    temperature: float = 0.0,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop: tuple[str, ...] = DEFAULT_STOP,
    val_generate: int = 8,
) -> dict[str, Any]:
    ensure_splits(config)
    if not adapter_exists(config.output_dir):
        raise FileNotFoundError(
            f"No adapter found in {config.output_dir}. Run python -m kiln train first."
        )

    generator = Generator(
        model_name=config.model_name,
        adapter_dir=str(config.output_dir),
        max_length=config.max_length,
    )
    val_examples = load_jsonl(config.val_path)
    dataset = InstructionDataset(val_examples, generator.tokenizer, config.max_length)

    with generator.model.disable_adapter():
        base_loss = mean_loss(generator.model, dataset, generator.tokenizer.pad_token_id)
    adapter_loss = mean_loss(generator.model, dataset, generator.tokenizer.pad_token_id)

    rows: list[dict[str, Any]] = []
    for prompt in load_suite():
        base_text = generator.generate(
            GenerationRequest(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="base",
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
        )
        adapter_text = generator.generate(
            GenerationRequest(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="adapter",
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
        )
        base_clean = base_text.strip()
        adapter_clean = adapter_text.strip()
        rows.append(
            {
                "prompt": prompt,
                "base": base_clean,
                "adapter": adapter_clean,
                "base_metrics": score_completion(base_clean),
                "adapter_metrics": score_completion(adapter_clean),
            }
        )

    heldout_rows: list[dict[str, Any]] = []
    sample = val_examples[: max(0, val_generate)]
    for example in sample:
        base_text = generator.generate(
            GenerationRequest(
                prompt=example.instruction,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="base",
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
        ).strip()
        adapter_text = generator.generate(
            GenerationRequest(
                prompt=example.instruction,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="adapter",
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
        ).strip()
        heldout_rows.append(
            {
                "id": example.id,
                "instruction": example.instruction,
                "reference": example.response,
                "base": base_text,
                "adapter": adapter_text,
                "base_overlap": score_overlap(base_text, example.response),
                "adapter_overlap": score_overlap(adapter_text, example.response),
            }
        )

    metrics = {
        "model_name": config.model_name,
        "adapter_dir": _display_path(config.output_dir),
        "val_examples": len(val_examples),
        "base_val_loss": round(base_loss, 6),
        "adapter_val_loss": round(adapter_loss, 6),
        "delta_val_loss": round(adapter_loss - base_loss, 6),
        "base_val_perplexity": round(perplexity(base_loss), 6),
        "adapter_val_perplexity": round(perplexity(adapter_loss), 6),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "stop": list(stop),
        "val_generate": len(sample),
        "base_text_metrics": mean_scores(rows, "base_metrics"),
        "adapter_text_metrics": mean_scores(rows, "adapter_metrics"),
        "base_overlap_metrics": mean_overlap(heldout_rows, "base_overlap") if heldout_rows else None,
        "adapter_overlap_metrics": mean_overlap(heldout_rows, "adapter_overlap") if heldout_rows else None,
        "generations": rows,
        "heldout": heldout_rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(metrics), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def evaluate_suite(
    generator: Any,
    prompts: list[str] | None = None,
    report_path: Path = DEFAULT_SUITE_REPORT,
    metrics_path: Path = DEFAULT_METRICS,
    max_new_tokens: int = 48,
    temperature: float = 0.0,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop: tuple[str, ...] = DEFAULT_STOP,
) -> dict[str, Any]:
    suite = list(prompts) if prompts is not None else load_suite()
    rows: list[dict[str, Any]] = []
    health = generator.health() if hasattr(generator, "health") else {}
    for prompt in suite:
        base_text = generator.generate(
            GenerationRequest(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="base",
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
        ).strip()
        adapter_text = generator.generate(
            GenerationRequest(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="adapter",
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
        ).strip()
        rows.append(
            {
                "prompt": prompt,
                "base": base_text,
                "adapter": adapter_text,
                "base_metrics": score_completion(base_text),
                "adapter_metrics": score_completion(adapter_text),
            }
        )
    metrics = {
        "kind": "suite",
        "model_name": health.get("model_name"),
        "adapter_dir": health.get("adapter_dir"),
        "val_examples": 0,
        "base_val_loss": None,
        "adapter_val_loss": None,
        "delta_val_loss": None,
        "base_val_perplexity": None,
        "adapter_val_perplexity": None,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "stop": list(stop),
        "val_generate": 0,
        "prompts": suite,
        "base_text_metrics": mean_scores(rows, "base_metrics"),
        "adapter_text_metrics": mean_scores(rows, "adapter_metrics"),
        "base_overlap_metrics": None,
        "adapter_overlap_metrics": None,
        "generations": rows,
        "heldout": [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(metrics), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def _fmt_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 10 else f"{value:.4f}"
    return str(value)


def _render_report(metrics: dict[str, Any]) -> str:
    stop = metrics.get("stop", [])
    stop_display = ", ".join(repr(item) for item in stop) if stop else "(none)"
    base_text = metrics.get("base_text_metrics") or {}
    adapter_text = metrics.get("adapter_text_metrics") or {}
    lines = [
        "# kiln eval report",
        "",
        "This report records pipeline outputs from a short CPU LoRA run.",
        "It is not a claim that the adapted model is a useful tutor.",
        "",
        f"- Model: `{metrics['model_name']}`",
        f"- Adapter: `{metrics['adapter_dir']}`",
        f"- Validation examples: {metrics['val_examples']}",
        f"- Base validation loss: {metrics.get('base_val_loss', 'n/a')}",
        f"- Adapter validation loss: {metrics.get('adapter_val_loss', 'n/a')}",
        f"- Adapter minus base: {metrics.get('delta_val_loss', 'n/a')}",
        f"- Base validation perplexity: {metrics.get('base_val_perplexity', 'n/a')}",
        f"- Adapter validation perplexity: {metrics.get('adapter_val_perplexity', 'n/a')}",
        (
            "- Decoding: "
            f"max_new_tokens={metrics['max_new_tokens']}, "
            f"temperature={metrics['temperature']}, "
            f"top_p={metrics.get('top_p', 1.0)}, "
            f"repetition_penalty={metrics.get('repetition_penalty', 1.0)}, "
            f"stop={stop_display}"
        ),
        "",
        "## Generation metrics",
        "",
        "Whitespace-token scores averaged over the prompt suite. Distinct-n is unique n-grams divided by n-gram count. Repetition rate is the share of tokens that already appeared earlier in the same completion.",
        "",
        "| Variant | Distinct-1 | Distinct-2 | Repetition rate | Mean length |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| Base | {_fmt_metric(base_text.get('distinct_1', 0))} | "
            f"{_fmt_metric(base_text.get('distinct_2', 0))} | "
            f"{_fmt_metric(base_text.get('repetition_rate', 0))} | "
            f"{_fmt_metric(base_text.get('completion_length', 0))} |"
        ),
        (
            f"| Adapter | {_fmt_metric(adapter_text.get('distinct_1', 0))} | "
            f"{_fmt_metric(adapter_text.get('distinct_2', 0))} | "
            f"{_fmt_metric(adapter_text.get('repetition_rate', 0))} | "
            f"{_fmt_metric(adapter_text.get('completion_length', 0))} |"
        ),
        "",
        "## Held-out overlap",
        "",
        (
            "Whitespace-token scores against the gold validation answers. "
            "Exact match ignores case and extra spaces. Token F1 is bag-of-words overlap. "
            "LCS F1 keeps order. These scores do not download extra models."
        ),
        "",
        "| Variant | Exact match | Token F1 | LCS F1 | Examples |",
        "| --- | ---: | ---: | ---: | ---: |",
        _overlap_row("Base", metrics.get("base_overlap_metrics"), metrics.get("val_generate", 0)),
        _overlap_row("Adapter", metrics.get("adapter_overlap_metrics"), metrics.get("val_generate", 0)),
        "",
        "## Side-by-side generations",
        "",
    ]
    for index, row in enumerate(metrics["generations"], start=1):
        base_scores = row.get("base_metrics") or score_completion(row["base"])
        adapter_scores = row.get("adapter_metrics") or score_completion(row["adapter"])
        lines.extend(
            [
                f"### Prompt {index}",
                "",
                row["prompt"],
                "",
                "**Base**",
                "",
                "```text",
                row["base"] or "(empty)",
                "```",
                "",
                (
                    f"distinct-1={base_scores['distinct_1']}, "
                    f"distinct-2={base_scores['distinct_2']}, "
                    f"repetition={base_scores['repetition_rate']}, "
                    f"length={base_scores['completion_length']}"
                ),
                "",
                "**Adapter**",
                "",
                "```text",
                row["adapter"] or "(empty)",
                "```",
                "",
                (
                    f"distinct-1={adapter_scores['distinct_1']}, "
                    f"distinct-2={adapter_scores['distinct_2']}, "
                    f"repetition={adapter_scores['repetition_rate']}, "
                    f"length={adapter_scores['completion_length']}"
                ),
                "",
            ]
        )
    return "\n".join(lines)


def _overlap_row(label: str, scores: dict[str, Any] | None, count: int) -> str:
    if not scores:
        return f"| {label} | n/a | n/a | n/a | {count} |"
    return (
        f"| {label} | {_fmt_metric(scores.get('exact_match', 0))} | "
        f"{_fmt_metric(scores.get('token_f1', 0))} | "
        f"{_fmt_metric(scores.get('lcs_f1', 0))} | "
        f"{count} |"
    )


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)
