"""Focused task: parse a home-device command into three fixed fields."""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kiln.paths import DATA_DIR

TASK_NAME = "home-commands"
TASK_DESCRIPTION = (
    "Parse a short home-device command into one line: "
    "device=<device>; room=<room>; level=<percent>."
)
TASK_DIR = DATA_DIR / "tasks" / TASK_NAME
SPLITS = ("train", "dev", "test")
FIELDS = ("device", "room", "level")
SPLIT_SIZES = {"train": 480, "dev": 60, "test": 120}
SEED = 17

# Each canonical value has surface forms the model must map back.
DEVICES = {
    "light": ("light", "lamp"),
    "fan": ("fan", "ventilator"),
    "speaker": ("speaker", "stereo"),
    "heater": ("heater", "radiator"),
    "blinds": ("blinds", "shades"),
}
ROOMS = {
    "kitchen": ("kitchen", "kitchen"),
    "bedroom": ("bedroom", "bed room"),
    "office": ("office", "study"),
    "garage": ("garage", "garage"),
    "lounge": ("lounge", "living room"),
    "hallway": ("hallway", "corridor"),
}
LEVELS = tuple(str(value) for value in range(5, 100, 5))

# Every phrasing belongs to exactly one split.
TEMPLATES = {
    "train": (
        "Set the {device} in the {room} to {level} percent.",
        "Turn the {room} {device} to {level}%.",
        "Please put the {device} in my {room} at {level} percent.",
        "In the {room}, set the {device} to {level}.",
        "{room} {device} {level}%",
        "Can you change the {device} in the {room} to {level} percent?",
        "I want the {room} {device} at {level} percent.",
        "Adjust the {device} to {level}% in the {room}.",
        "Make the {device} in the {room} {level} percent.",
        "{level} percent for the {device} in the {room}, please.",
        "Could you set the {room} {device} level to {level}?",
        "Hey, bring the {device} in the {room} to {level}%.",
        "The {device} in the {room} should be at {level} percent.",
        "For the {room}, put the {device} on {level} percent.",
    ),
    "dev": (
        "Would you move the {room} {device} to {level} percent now?",
        "Over in the {room}, I need the {device} at {level}%.",
        "Go to {level} percent on the {device} in the {room}.",
    ),
    "test": (
        "I'd like the {device} over in the {room} set at {level} percent.",
        "Switch the {room} {device} over to {level}%, thanks.",
        "Let the {device} run at {level} percent in the {room}.",
        "Now in the {room}: {device} to {level} percent.",
        "Kindly have the {room}'s {device} at a level of {level}.",
    ),
}


@dataclass(frozen=True)
class TaskExample:
    id: str
    instruction: str
    response: str
    template: str
    fields: dict[str, str]

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "instruction": self.instruction,
            "response": self.response,
            "template": self.template,
            "fields": dict(self.fields),
        }


def format_answer(fields: dict[str, str]) -> str:
    return "; ".join(f"{name}={fields[name]}" for name in FIELDS)


def build_splits(seed: int = SEED) -> dict[str, list[TaskExample]]:
    """Assign each (device, room, level) target and each phrasing to one split."""
    rng = random.Random(seed)
    targets = list(itertools.product(DEVICES, ROOMS, LEVELS))
    rng.shuffle(targets)
    held_out = SPLIT_SIZES["dev"] + SPLIT_SIZES["test"]
    pools = {
        "dev": targets[: SPLIT_SIZES["dev"]],
        "test": targets[SPLIT_SIZES["dev"] : held_out],
        "train": targets[held_out:],
    }
    splits: dict[str, list[TaskExample]] = {}
    for split in SPLITS:
        pool = pools[split]
        templates = TEMPLATES[split]
        rows = []
        seen: set[str] = set()
        index = 0
        while len(rows) < SPLIT_SIZES[split]:
            device, room, level = pool[index % len(pool)]
            slot = (index + index // len(pool)) % len(templates)
            index += 1
            text = templates[slot].format(
                device=rng.choice(DEVICES[device]),
                room=rng.choice(ROOMS[room]),
                level=level,
            )
            text = text[0].upper() + text[1:]
            if text in seen:
                continue
            seen.add(text)
            fields = {"device": device, "room": room, "level": level}
            rows.append(
                TaskExample(
                    id=f"{split}-{len(rows) + 1:03d}",
                    instruction=text,
                    response=format_answer(fields),
                    template=f"{split}-t{slot + 1:02d}",
                    fields=fields,
                )
            )
        splits[split] = rows
    return splits


def write_splits(root: Path = TASK_DIR, seed: int = SEED) -> dict[str, Any]:
    splits = build_splits(seed)
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        body = "".join(json.dumps(row.to_record()) + "\n" for row in rows)
        (root / f"{split}.jsonl").write_text(body, encoding="utf-8", newline="\n")
    return describe_task(root)


def load_split(split: str, root: Path = TASK_DIR) -> list[TaskExample]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {', '.join(SPLITS)}")
    path = root / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Task split not found: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(TaskExample(**json.loads(line)))
    return rows


def _normalize(text: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def check_leakage(splits: dict[str, list[TaskExample]]) -> dict[str, Any]:
    """Count ids, commands, targets, and phrasings shared across splits."""
    keys = {
        "id": lambda row: row.id,
        "command": lambda row: _normalize(row.instruction),
        "target": lambda row: tuple(row.fields[name] for name in FIELDS),
        "template": lambda row: row.template,
    }
    overlaps = {}
    for name, key in keys.items():
        total = 0
        for left, right in itertools.combinations(splits, 2):
            total += len({key(row) for row in splits[left]} & {key(row) for row in splits[right]})
        overlaps[name] = total
    unseen: dict[str, list[str]] = {}
    for field in FIELDS:
        known = {row.fields[field] for row in splits.get("train", [])}
        other = {row.fields[field] for split, rows in splits.items() if split != "train" for row in rows}
        if other - known:
            unseen[field] = sorted(other - known)
    return {"ok": not any(overlaps.values()), "overlaps": overlaps, "unseen_values": unseen}


def describe_task(root: Path = TASK_DIR) -> dict[str, Any]:
    splits = {split: load_split(split, root) for split in SPLITS}
    return {
        "name": TASK_NAME,
        "description": TASK_DESCRIPTION,
        "fields": {"device": list(DEVICES), "room": list(ROOMS), "level": list(LEVELS)},
        "splits": {
            split: {
                "examples": len(rows),
                "templates": len({row.template for row in rows}),
                "targets": len({row.response for row in rows}),
            }
            for split, rows in splits.items()
        },
        "leakage": check_leakage(splits),
        "sample": splits["train"][0].to_record(),
    }
