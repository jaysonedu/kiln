from __future__ import annotations

from pathlib import Path

import pytest

from kiln.config import load_config
from kiln.paths import CONFIGS_DIR
from kiln.train import adapter_exists, train_lora


@pytest.mark.download
def test_smoke_lora_train_writes_adapter(tmp_path: Path) -> None:
    config = load_config(CONFIGS_DIR / "smoke.yaml")
    config.output_dir = tmp_path / "adapter"
    config.max_steps = 2
    config.logging_steps = 1
    summary = train_lora(config)
    assert adapter_exists(config.output_dir)
    assert (config.output_dir / "train_summary.json").is_file()
    assert (config.output_dir / "loss_history.json").is_file()
    assert summary["device"] == "cpu"
    assert "loss_history" in summary
    assert summary["train_examples"] > 0
    assert "train_loss" in summary["metrics"] or "loss" in summary["metrics"]
