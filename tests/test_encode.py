from __future__ import annotations

from kiln.data import Example
from kiln.train import encode_example, pad_batch


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True, truncation: bool = False, max_length: int | None = None):
        pieces = text.replace("\n", " ").split()
        ids = [abs(hash(piece)) % 50 + 1 for piece in pieces]
        if add_special_tokens:
            ids = [99, *ids]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_encode_example_masks_instruction_prefix() -> None:
    example = Example(
        id="kt-test",
        instruction="Explain hashing.",
        response="Hashing maps keys to buckets.",
    )
    encoded = encode_example(example, FakeTokenizer(), max_length=64)
    assert len(encoded.input_ids) == len(encoded.labels)
    assert any(label == -100 for label in encoded.labels)
    assert any(label != -100 for label in encoded.labels)


def test_pad_batch_extends_labels_with_ignore_index() -> None:
    features = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
        {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5]},
    ]
    batch = pad_batch(features, pad_token_id=0)
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"][1, 2].item() == -100
    assert batch["attention_mask"][1, 2].item() == 0
