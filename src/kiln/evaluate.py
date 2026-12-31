"""Compare base and adapter validation loss and side-by-side generations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiln.config import TrainConfig
from kiln.data import load_jsonl
from kiln.generate import GenerationRequest, Generator
from kiln.paths import ARTIFACTS_DIR, REPO_ROOT
from kiln.prompts import EVAL_PROMPTS
from kiln.train import InstructionDataset, adapter_exists, ensure_splits, pad_batch

DEFAULT_REPORT = ARTIFACTS_DIR / "eval_report.md"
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

    rows: list[dict[str, str]] = []
    for prompt in EVAL_PROMPTS:
        base_text = generator.generate(
            GenerationRequest(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="base",
            )
        )
        adapter_text = generator.generate(
            GenerationRequest(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                variant="adapter",
            )
        )
        rows.append({"prompt": prompt, "base": base_text.strip(), "adapter": adapter_text.strip()})

    metrics = {
        "model_name": config.model_name,
        "adapter_dir": _display_path(config.output_dir),
        "val_examples": len(val_examples),
        "base_val_loss": round(base_loss, 6),
        "adapter_val_loss": round(adapter_loss, 6),
        "delta_val_loss": round(adapter_loss - base_loss, 6),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "generations": rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(metrics), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def _render_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# kiln eval report",
        "",
        "tiny-gpt2 is a randomly initialized toy checkpoint. This report records pipeline outputs,",
        "not a claim that the adapted model is a useful tutor.",
        "",
        f"- Model: `{metrics['model_name']}`",
        f"- Adapter: `{metrics['adapter_dir']}`",
        f"- Validation examples: {metrics['val_examples']}",
        f"- Base validation loss: {metrics['base_val_loss']}",
        f"- Adapter validation loss: {metrics['adapter_val_loss']}",
        f"- Adapter minus base: {metrics['delta_val_loss']}",
        f"- Decoding: max_new_tokens={metrics['max_new_tokens']}, temperature={metrics['temperature']}",
        "",
        "## Side-by-side generations",
        "",
    ]
    for index, row in enumerate(metrics["generations"], start=1):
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
                "**Adapter**",
                "",
                "```text",
                row["adapter"] or "(empty)",
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)
