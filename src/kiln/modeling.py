"""Load causal LMs, including older public checkpoints on modern PyTorch."""

from __future__ import annotations

from typing import Any


def load_causal_lm(model_name: str) -> Any:
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model_name)
    except Exception as exc:
        if not _is_legacy_bin_error(exc):
            raise
        return _load_legacy_pytorch_bin(model_name)


def _is_legacy_bin_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    names = {type(exc).__name__, type(exc).__cause__.__name__ if exc.__cause__ else ""}
    return (
        "weights_only" in text
        or "zipfile format" in text
        or "UnpicklingError" in names
    )


def _load_legacy_pytorch_bin(model_name: str) -> Any:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_config(config)
    weights_path = hf_hub_download(repo_id=model_name, filename="pytorch_model.bin")
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.endswith("attn.bias")]
    if missing:
        raise RuntimeError(f"Legacy checkpoint for {model_name} is missing keys: {missing[:8]}")
    model.tie_weights()
    return model
