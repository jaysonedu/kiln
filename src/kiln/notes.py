"""Short notes stored beside a saved LoRA adapter."""

from __future__ import annotations

from pathlib import Path

NOTE_NAME = "note.txt"
MAX_NOTE = 280


def note_path(adapter_dir: Path) -> Path:
    return Path(adapter_dir) / NOTE_NAME


def load_note(adapter_dir: Path) -> str:
    path = note_path(adapter_dir)
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def save_note(adapter_dir: Path, note: str) -> str:
    text = " ".join(str(note).split())
    if len(text) > MAX_NOTE:
        raise ValueError(f"note must be at most {MAX_NOTE} characters")
    path = note_path(adapter_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if text:
        path.write_text(text + "\n", encoding="utf-8")
    elif path.is_file():
        path.unlink()
    return text
