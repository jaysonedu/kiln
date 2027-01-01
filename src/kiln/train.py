"""CPU LoRA fine-tuning with Transformers and PEFT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kiln.config import TrainConfig
from kiln.data import Example, format_example, format_prompt, load_jsonl, load_tokenizer, prepare_dataset
from kiln.history import write_loss_history
from kiln.paths import DEFAULT_TRAIN, DEFAULT_VAL


@dataclass
class EncodedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


def ensure_splits(config: TrainConfig) -> None:
    if config.train_path.is_file() and config.val_path.is_file():
        return
    prepare_dataset(
        train_path=config.train_path if config.train_path else DEFAULT_TRAIN,
        val_path=config.val_path if config.val_path else DEFAULT_VAL,
        model_name=config.model_name,
        max_length=config.max_length,
        seed=config.seed,
    )


def encode_example(
    example: Example, tokenizer: Any, max_length: int, append_eos: bool = False
) -> EncodedExample:
    text = format_example(example)
    # Reserve one position so the end-of-answer token is never truncated away.
    budget = max_length - 1 if append_eos else max_length
    prefix = format_prompt(example.instruction)
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=budget,
    )
    prefix_ids = tokenizer(prefix, add_special_tokens=True, truncation=True, max_length=budget)[
        "input_ids"
    ]
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded["attention_mask"])
    if append_eos:
        input_ids.append(tokenizer.eos_token_id)
        attention_mask.append(1)
    labels = list(input_ids)
    prefix_len = min(len(prefix_ids), len(labels))
    for index in range(prefix_len):
        labels[index] = -100
    if all(label == -100 for label in labels):
        labels[-1] = input_ids[-1]
    return EncodedExample(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class InstructionDataset:
    def __init__(
        self, examples: list[Example], tokenizer: Any, max_length: int, append_eos: bool = False
    ) -> None:
        self.rows = [encode_example(example, tokenizer, max_length, append_eos) for example in examples]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.rows[index]
        return {
            "input_ids": row.input_ids,
            "attention_mask": row.attention_mask,
            "labels": row.labels,
        }


def pad_batch(features: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(item["input_ids"]) for item in features)
    input_ids = []
    attention_mask = []
    labels = []
    for item in features:
        pad = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(item["attention_mask"] + [0] * pad)
        labels.append(item["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def build_lora_model(config: TrainConfig) -> tuple[Any, Any]:
    from peft import LoraConfig, TaskType, get_peft_model

    from kiln.modeling import load_causal_lm

    tokenizer = load_tokenizer(config.model_name)
    model = load_causal_lm(config.model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    gpt2_family = "gpt2" in config.model_name.lower()
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        fan_in_fan_out=gpt2_family,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tokenizer


def train_lora(config: TrainConfig) -> dict[str, Any]:
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(config.seed)
    ensure_splits(config)
    train_examples = load_jsonl(config.train_path)
    val_examples = load_jsonl(config.val_path)
    model, tokenizer = build_lora_model(config)
    train_ds = InstructionDataset(train_examples, tokenizer, config.max_length, config.append_eos)
    val_ds = InstructionDataset(val_examples, tokenizer, config.max_length, config.append_eos)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    train_kwargs: dict[str, Any] = dict(
        output_dir=str(config.output_dir / "runs"),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        num_train_epochs=config.epochs,
        max_steps=config.max_steps,
        warmup_steps=config.warmup_steps,
        lr_scheduler_type=config.lr_scheduler,
        logging_steps=config.logging_steps,
        save_strategy="no",
        report_to=[],
        seed=config.seed,
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        use_cpu=not use_cuda,
    )
    if config.eval_steps > 0:
        train_kwargs["eval_strategy"] = "steps"
        train_kwargs["eval_steps"] = config.eval_steps
    else:
        train_kwargs["eval_strategy"] = "no"
    args = TrainingArguments(**train_kwargs)

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        return pad_batch(features, tokenizer.pad_token_id)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
    )
    train_result = trainer.train()
    metrics = dict(train_result.metrics)
    eval_metrics = trainer.evaluate()
    metrics.update(eval_metrics)

    adapter_dir = config.output_dir
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    history = write_loss_history(adapter_dir, list(trainer.state.log_history))
    summary = {
        "model_name": config.model_name,
        "adapter_dir": str(adapter_dir),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "device": "cuda" if use_cuda else "cpu",
        "metrics": metrics,
        "config": config.to_dict(),
        "loss_history": history,
    }
    (adapter_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def adapter_exists(path: Path) -> bool:
    return (path / "adapter_config.json").is_file()
