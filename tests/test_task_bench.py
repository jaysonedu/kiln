from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiln import task_bench
from kiln.cli import main
from kiln.config import load_config
from kiln.data import Example, format_prompt
from kiln.paths import CONFIGS_DIR, REPO_ROOT
from kiln.task_data import load_split
from kiln.task_metrics import score_predictions
from kiln.train import encode_example


class CharTokenizer:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None):
        ids = [ord(ch) for ch in text][:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_append_eos_supervises_the_end_token() -> None:
    row = Example("a", "go", "ok")
    plain = encode_example(row, CharTokenizer(), 128)
    ended = encode_example(row, CharTokenizer(), 128, append_eos=True)
    assert ended.input_ids == [*plain.input_ids, 0]
    assert ended.labels[-1] == 0 and len(ended.attention_mask) == len(ended.input_ids)
    cut = encode_example(row, CharTokenizer(), 20, append_eos=True)
    assert len(cut.input_ids) == 20 and cut.input_ids[-1] == 0


def test_existing_configs_keep_their_defaults() -> None:
    for name in ("demo.yaml", "demo-distilgpt2.yaml", "smoke.yaml"):
        config = load_config(CONFIGS_DIR / name)
        assert not config.append_eos and config.lr_scheduler == "linear"


def test_recipes_share_model_data_and_budget() -> None:
    demo = load_config(CONFIGS_DIR / "demo.yaml")
    old, new = load_config(task_bench.DEFAULT_BASELINE), load_config(task_bench.DEFAULT_RECIPE)
    for key in ("model_name", "lora_rank", "lora_alpha", "target_modules", "learning_rate", "max_steps", "append_eos"):
        assert getattr(old, key) == getattr(demo, key)
    budget = lambda c: c.max_steps * c.batch_size * c.gradient_accumulation_steps
    assert budget(old) == budget(new)
    assert (old.model_name, old.train_path, old.val_path) == (new.model_name, new.train_path, new.val_path)
    assert new.val_path.name == "dev.jsonl"


def test_bad_scheduler_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text((CONFIGS_DIR / "smoke.yaml").read_text() + "lr_scheduler: zigzag\n")
    with pytest.raises(ValueError, match="lr_scheduler"):
        load_config(path)


def test_few_shot_prompt_ends_with_closest_example_then_query() -> None:
    train = load_split("train")
    query = train[5].instruction
    prompt = task_bench.few_shot_prompt(query, train, shots=3)
    assert prompt.startswith("### Instruction:")
    assert prompt.count("### Instruction:") == 4
    assert prompt.endswith(f"{train[5].response}\n\n{format_prompt(query)}")
    assert task_bench.lookup_baseline([train[5]], train) == [train[5].response]


def test_benchmark_flow_without_a_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = {format_prompt(row.instruction): row.response for row in load_split("test")}

    class Fake:
        def __init__(self, good: bool) -> None:
            self.good = good

        def predict(self, prompts, use_adapter=True):
            return [answers[p] if self.good and use_adapter else "no idea" for p in prompts]

    monkeypatch.setattr(task_bench, "load_predictor", lambda cfg: Fake(cfg.output_dir.name == "task-recipe-s3"))
    monkeypatch.setattr(task_bench, "_recipe_summary", lambda cfg: {"seed": cfg.seed})
    out = tmp_path / "r.json"
    result = task_bench.run_benchmark(output=out, seed=3, limit=5)
    assert json.loads(out.read_text()) == result
    scores = {s["name"]: s["exact_match"] for s in result["systems"]}
    assert scores["recipe"] == 1.0 and scores["baseline_recipe"] == 0.0 and len(scores) == 6
    assert result["comparisons"][0]["wins"] == 5
    assert result["recipes"]["recipe"]["seed"] == 3


def test_benchmark_rejects_unsafe_setups(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="held out"):
        task_bench.run_benchmark(split="train")
    with pytest.raises(ValueError, match="task train split"):
        task_bench.run_benchmark(recipe_path=CONFIGS_DIR / "demo.yaml")
    assert main(["task-bench", "--recipe", str(tmp_path / "missing.yaml")]) == 1


def test_recorded_results_rescore_identically() -> None:
    recorded = json.loads((REPO_ROOT / "docs" / "results" / "home-commands.json").read_text())
    examples = load_split(recorded["split"])
    for system in recorded["systems"]:
        outputs = {case["id"]: case["outputs"][system["name"]]["text"] for case in recorded["cases"]}
        assert score_predictions(examples, outputs)["exact_match"] == system["exact_match"]
