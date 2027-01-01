"""Load and validate training YAML configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from kiln.paths import CONFIGS_DIR, REPO_ROOT

DEFAULT_CONFIG = CONFIGS_DIR / "smoke.yaml"
REQUIRED_FIELDS = (
    "model_name",
    "output_dir",
    "lora_rank",
    "lora_alpha",
    "learning_rate",
)


@dataclass
class TrainConfig:
    model_name: str
    output_dir: Path
    train_path: Path
    val_path: Path
    max_length: int = 128
    lora_rank: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["c_attn"])
    learning_rate: float = 5e-4
    weight_decay: float = 0.0
    epochs: float = 1.0
    max_steps: int = 8
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 0
    logging_steps: int = 1
    eval_steps: int = 0
    seed: int = 17
    append_eos: bool = False
    lr_scheduler: str = "linear"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "output_dir": str(self.output_dir),
            "train_path": str(self.train_path),
            "val_path": str(self.val_path),
            "max_length": self.max_length,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "max_steps": self.max_steps,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "warmup_steps": self.warmup_steps,
            "logging_steps": self.logging_steps,
            "eval_steps": self.eval_steps,
            "seed": self.seed,
            "append_eos": self.append_eos,
            "lr_scheduler": self.lr_scheduler,
        }


def _resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def load_config(path: Path | str | None = None) -> TrainConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{config_path}: expected a mapping")
    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"{config_path}: missing fields {missing}")

    target_modules = payload.get("target_modules", ["c_attn"])
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    if not isinstance(target_modules, list) or not target_modules:
        raise ValueError("target_modules must be a non-empty list")

    config = TrainConfig(
        model_name=str(payload["model_name"]),
        output_dir=_resolve(payload["output_dir"]),
        train_path=_resolve(payload.get("train_path", "data/processed/train.jsonl")),
        val_path=_resolve(payload.get("val_path", "data/processed/val.jsonl")),
        max_length=int(payload.get("max_length", 128)),
        lora_rank=int(payload["lora_rank"]),
        lora_alpha=int(payload["lora_alpha"]),
        lora_dropout=float(payload.get("lora_dropout", 0.05)),
        target_modules=[str(item) for item in target_modules],
        learning_rate=float(payload["learning_rate"]),
        weight_decay=float(payload.get("weight_decay", 0.0)),
        epochs=float(payload.get("epochs", 1)),
        max_steps=int(payload.get("max_steps", -1)),
        batch_size=int(payload.get("batch_size", 2)),
        gradient_accumulation_steps=int(payload.get("gradient_accumulation_steps", 1)),
        warmup_steps=int(payload.get("warmup_steps", 0)),
        logging_steps=int(payload.get("logging_steps", 1)),
        eval_steps=int(payload.get("eval_steps", 0)),
        seed=int(payload.get("seed", 17)),
        append_eos=bool(payload.get("append_eos", False)),
        lr_scheduler=str(payload.get("lr_scheduler", "linear")),
    )
    _validate(config)
    return config


def _validate(config: TrainConfig) -> None:
    if config.lora_rank < 1:
        raise ValueError("lora_rank must be >= 1")
    if config.lora_alpha < 1:
        raise ValueError("lora_alpha must be >= 1")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if config.max_length < 8:
        raise ValueError("max_length must be >= 8")
    if config.max_steps == 0:
        raise ValueError("max_steps must be -1 or a positive integer")
    if config.eval_steps < 0:
        raise ValueError("eval_steps must be 0 or a positive integer")
    if config.lr_scheduler not in ("linear", "cosine", "constant", "constant_with_warmup"):
        raise ValueError(f"unsupported lr_scheduler {config.lr_scheduler!r}")
    if config.logging_steps < 1:
        raise ValueError("logging_steps must be >= 1")
