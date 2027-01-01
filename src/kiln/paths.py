"""Repository-relative paths used by the CLI and tests."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CONFIGS_DIR = REPO_ROOT / "configs"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
DEFAULT_INSTRUCTIONS = DATA_DIR / "instructions.jsonl"
DEFAULT_TRAIN = PROCESSED_DIR / "train.jsonl"
DEFAULT_VAL = PROCESSED_DIR / "val.jsonl"
DEFAULT_STATS = ARTIFACTS_DIR / "data_stats.json"
