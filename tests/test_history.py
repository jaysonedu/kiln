from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiln.config import load_config
from kiln.history import extract_loss_history, load_run, write_loss_history
from kiln.paths import CONFIGS_DIR


def test_extract_loss_history_splits_train_and_eval_rows() -> None:
    history = extract_loss_history(
        [
            {"loss": 4.8, "step": 20, "learning_rate": 0.0002},
            {"eval_loss": 4.5, "step": 40},
            {"loss": 4.2, "step": 40},
            {"eval_loss": 4.1, "epoch": 1.0, "step": 80},
            {"train_runtime": 12.0, "step": 80},
        ]
    )
    assert history["train"] == [
        {"step": 20, "loss": 4.8},
        {"step": 40, "loss": 4.2},
    ]
    assert history["eval"] == [
        {"step": 40, "eval_loss": 4.5},
        {"step": 80, "eval_loss": 4.1},
    ]


def test_write_and_load_run_round_trip(tmp_path: Path) -> None:
    write_loss_history(tmp_path, [{"loss": 3.2, "step": 1}, {"eval_loss": 3.0, "step": 2}])
    (tmp_path / "train_summary.json").write_text(
        json.dumps({"model_name": "sshleifer/tiny-gpt2", "metrics": {"train_loss": 3.2}}),
        encoding="utf-8",
    )
    payload = load_run(tmp_path)
    assert payload["model_name"] == "sshleifer/tiny-gpt2"
    assert payload["loss_history"]["train"][0]["loss"] == 3.2
    assert payload["loss_history"]["eval"][0]["eval_loss"] == 3.0


def test_load_run_requires_summary(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No train summary"):
        load_run(tmp_path)


def test_demo_config_records_eval_steps() -> None:
    config = load_config(CONFIGS_DIR / "demo.yaml")
    assert config.eval_steps == 40
    smoke = load_config(CONFIGS_DIR / "smoke.yaml")
    assert smoke.eval_steps == 0


def test_negative_eval_steps_raise(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "\n".join(
            [
                "model_name: sshleifer/tiny-gpt2",
                "output_dir: checkpoints/tmp",
                "lora_rank: 4",
                "lora_alpha: 8",
                "learning_rate: 0.0005",
                "eval_steps: -1",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="eval_steps"):
        load_config(path)
