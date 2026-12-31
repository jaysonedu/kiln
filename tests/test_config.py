from __future__ import annotations

from pathlib import Path

import pytest

from kiln.config import load_config
from kiln.paths import CONFIGS_DIR


def test_smoke_config_loads() -> None:
    config = load_config(CONFIGS_DIR / "smoke.yaml")
    assert config.model_name == "sshleifer/tiny-gpt2"
    assert config.lora_rank == 4
    assert config.lora_alpha == 8
    assert config.max_steps == 8
    assert config.learning_rate == pytest.approx(5e-4)
    assert "c_attn" in config.target_modules
    assert config.output_dir.name == "smoke"


def test_demo_config_loads() -> None:
    config = load_config(CONFIGS_DIR / "demo.yaml")
    assert config.model_name == "sshleifer/tiny-gpt2"
    assert config.max_steps == 80
    assert config.lora_rank == 8


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_invalid_rank_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "\n".join(
            [
                "model_name: sshleifer/tiny-gpt2",
                "output_dir: checkpoints/tmp",
                "lora_rank: 0",
                "lora_alpha: 8",
                "learning_rate: 0.0005",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lora_rank"):
        load_config(path)
