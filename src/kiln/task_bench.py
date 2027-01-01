"""Before/after benchmark for the focused task."""

from __future__ import annotations

import json
import re
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

from kiln.config import TrainConfig, load_config
from kiln.data import _display_path, format_example, format_prompt
from kiln.paths import ARTIFACTS_DIR, CONFIGS_DIR
from kiln.task_data import TASK_DIR, TASK_NAME, TaskExample, check_leakage, load_split
from kiln.task_metrics import first_line, paired_comparison, score_predictions

DEFAULT_RESULTS = ARTIFACTS_DIR / "task_results.json"
DEFAULT_BASELINE = CONFIGS_DIR / "task-baseline.yaml"
DEFAULT_RECIPE = CONFIGS_DIR / "task-recipe.yaml"
DEFAULT_ABLATION = CONFIGS_DIR / "task-baseline-eos.yaml"
MAX_NEW_TOKENS = 24
SHOTS = 8  # Chosen on dev over 2 and 4.
LABELS = {
    "baseline_recipe": "LoRA, original recipe",
    "baseline_eos": "LoRA, original recipe + end token",
    "recipe": "LoRA, improved recipe",
}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d+", text.lower()))


def nearest(instruction: str, train: Sequence[TaskExample], k: int) -> list[TaskExample]:
    """Training examples with the highest word overlap, closest first."""
    query = _words(instruction)

    def overlap(row: TaskExample) -> float:
        words = _words(row.instruction)
        return len(query & words) / len(query | words)

    return sorted(train, key=lambda row: (-overlap(row), row.id))[:k]


def few_shot_prompt(instruction: str, train: Sequence[TaskExample], shots: int = SHOTS) -> str:
    # The closest example goes last, next to the question.
    demos = [format_example(row) for row in reversed(nearest(instruction, train, shots))]
    return "\n\n".join([*demos, format_prompt(instruction)])


def lookup_baseline(examples: Sequence[TaskExample], train: Sequence[TaskExample]) -> list[str]:
    """Copy the answer of the most similar training command. No model involved."""
    return [nearest(row.instruction, train, 1)[0].response for row in examples]


class BatchPredictor:
    """Greedy batched decoding with no repetition penalty."""

    def __init__(self, model: Any, tokenizer: Any, batch_size: int = 16) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.tokenizer.padding_side = "left"
        self.model.eval()

    def predict(self, prompts: Sequence[str], use_adapter: bool = True) -> list[str]:
        import torch

        context = nullcontext() if use_adapter or not hasattr(self.model, "disable_adapter") else self.model.disable_adapter()
        outputs: list[str] = []
        with torch.no_grad(), context:
            for start in range(0, len(prompts), self.batch_size):
                batch = list(prompts[start : start + self.batch_size])
                encoded = self.tokenizer(batch, return_tensors="pt", padding=True)
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    repetition_penalty=1.0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                new_tokens = generated[:, encoded["input_ids"].shape[1] :]
                outputs.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        return outputs


def load_predictor(config: TrainConfig) -> BatchPredictor:
    from kiln.generate import Generator

    generator = Generator(config.model_name, str(config.output_dir), config.max_length)
    if not generator.adapter_loaded:
        raise FileNotFoundError(f"No adapter in {config.output_dir}. Run train first or pass --train.")
    return BatchPredictor(generator.model, generator.tokenizer)


def run_system(name: str, label: str, examples: Sequence[TaskExample], outputs: Callable[[], list[str]]) -> dict[str, Any]:
    started = time.perf_counter()
    predicted = outputs()
    seconds = time.perf_counter() - started
    report = score_predictions(examples, {row.id: text for row, text in zip(examples, predicted, strict=True)})
    return {"name": name, "label": label, "seconds": round(seconds, 1), **report}


def compare_systems(systems: Sequence[dict[str, Any]], target: str) -> list[dict[str, Any]]:
    hits = {system["name"]: [row["exact"] for row in system["rows"]] for system in systems}
    return [
        {"before": name, "after": target, **paired_comparison(values, hits[target])}
        for name, values in hits.items()
        if name != target
    ]


def assemble(
    examples: Sequence[TaskExample], systems: Sequence[dict[str, Any]], target: str, meta: dict[str, Any]
) -> dict[str, Any]:
    cases = []
    for index, row in enumerate(examples):
        cases.append(
            {
                "id": row.id,
                "template": row.template,
                "instruction": row.instruction,
                "expected": row.response,
                "outputs": {
                    system["name"]: {
                        "text": first_line(system["rows"][index]["output"]),
                        "exact": system["rows"][index]["exact"],
                    }
                    for system in systems
                },
            }
        )
    return {
        "task": TASK_NAME,
        **meta,
        "count": len(examples),
        "target": target,
        "systems": [{key: value for key, value in system.items() if key != "rows"} for system in systems],
        "comparisons": compare_systems(systems, target),
        "cases": cases,
    }


def _recipe_summary(config: TrainConfig) -> dict[str, Any]:
    summary = json.loads((config.output_dir / "train_summary.json").read_text(encoding="utf-8"))
    keys = ("lora_rank", "lora_alpha", "target_modules", "learning_rate", "lr_scheduler", "append_eos",
            "max_steps", "batch_size", "gradient_accumulation_steps", "warmup_steps", "seed")
    settings = config.to_dict()
    return {
        **{key: settings[key] for key in keys},
        "adapter": _display_path(config.output_dir),
        "train_seconds": round(summary["metrics"]["train_runtime"], 1),
        "dev_loss": round(summary["metrics"]["eval_loss"], 6),
    }


def run_benchmark(
    baseline_path: Path = DEFAULT_BASELINE,
    recipe_path: Path = DEFAULT_RECIPE,
    split: str = "test",
    output: Path = DEFAULT_RESULTS,
    train: bool = False,
    seed: int | None = None,
    limit: int | None = None,
    ablation_path: Path | None = DEFAULT_ABLATION,
    root: Path = TASK_DIR,
) -> dict[str, Any]:
    from kiln.train import train_lora

    configs = {"baseline_recipe": load_config(baseline_path)}
    if ablation_path is not None:
        configs["baseline_eos"] = load_config(ablation_path)
    configs["recipe"] = load_config(recipe_path)
    if len({cfg.model_name for cfg in configs.values()}) != 1:
        raise ValueError("all configs must use the same base model")
    if seed is not None:
        configs = {
            name: replace(cfg, seed=seed, output_dir=cfg.output_dir.with_name(f"{cfg.output_dir.name}-s{seed}"))
            for name, cfg in configs.items()
        }
    train_rows = load_split("train", root)
    examples = load_split(split, root)
    if split == "train" or not check_leakage({"train": train_rows, split: examples})["ok"]:
        raise ValueError("benchmark split must be held out from train")
    for cfg in configs.values():
        if cfg.train_path != (root / "train.jsonl").resolve() or cfg.val_path == (root / "test.jsonl").resolve():
            raise ValueError("configs must train on the task train split and keep the test split unused")
    if limit:
        examples = examples[:limit]
    if train:
        for cfg in configs.values():
            train_lora(cfg)

    plain = [format_prompt(row.instruction) for row in examples]
    shots = [few_shot_prompt(row.instruction, train_rows) for row in examples]
    systems = [
        run_system("lookup", "Copy nearest training answer (no model)", examples, lambda: lookup_baseline(examples, train_rows)),
    ]
    for name, cfg in configs.items():
        predictor = load_predictor(cfg)
        if name == "baseline_recipe":
            systems.append(run_system("zero_shot", "Base model, zero-shot", examples, lambda: predictor.predict(plain, use_adapter=False)))
            systems.append(run_system("few_shot", f"Base model, {SHOTS} retrieved examples", examples, lambda: predictor.predict(shots, use_adapter=False)))
        systems.append(run_system(name, LABELS[name], examples, lambda: predictor.predict(plain)))
        del predictor
    meta = {
        "split": split,
        "model_name": configs["recipe"].model_name,
        "decoding": {"strategy": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": 1.0},
        "few_shot": {"shots": SHOTS, "selection": "word overlap with training commands"},
        "recipes": {name: _recipe_summary(cfg) for name, cfg in configs.items()},
    }
    results = assemble(examples, systems, "recipe", meta)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return results
