from __future__ import annotations

import json

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.serve import build_stub_app
from kiln.tokenize_preview import preview_tokens


class FakeTokenizer:
    name_or_path = "fake-tokenizer"

    def __call__(self, text: str, add_special_tokens: bool = True, truncation: bool = False):
        pieces = text.replace("\n", " ").split()
        ids = list(range(1, len(pieces) + 1))
        if add_special_tokens:
            ids = [99, *ids]
        return {"input_ids": ids}

    def convert_ids_to_tokens(self, token_ids: list[int]) -> list[str]:
        return [f"t{item}" for item in token_ids]


def test_preview_tokens_wraps_instruction_and_counts_whitespace() -> None:
    report = preview_tokens("Explain what a hash map is.")
    assert report["formatted"].startswith("### Instruction:\nExplain what a hash map is.")
    assert report["formatted"].endswith("### Response:\n")
    assert report["tokenizer"] == "whitespace"
    assert report["token_count"] == len(report["tokens"])
    assert report["token_count"] > 4
    assert "Explain" in report["tokens"]


def test_preview_tokens_uses_supplied_tokenizer() -> None:
    report = preview_tokens("What is LoRA?", tokenizer=FakeTokenizer())
    assert report["tokenizer"] == "fake-tokenizer"
    assert report["token_ids"][0] == 99
    assert report["token_count"] == len(report["tokens"]) == len(report["token_ids"])
    assert report["tokens"][0] == "t99"


def test_tokenize_endpoint_uses_stub_generator() -> None:
    client = TestClient(build_stub_app())
    response = client.post("/tokenize", json={"prompt": "What is LoRA?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["token_count"] > 0
    assert payload["tokenizer"] == "whitespace"
    assert "LoRA?" in payload["tokens"] or "LoRA?" in payload["formatted"]
    empty = client.post("/tokenize", json={"prompt": ""})
    assert empty.status_code == 422


def test_index_exposes_token_preview() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "preview-tokens" in page.text
    assert "Preview tokens" in page.text
    script = client.get("/ui/app.js")
    assert "/tokenize" in script.text


def test_tokenize_cli_stub(capsys) -> None:
    assert main(["tokenize", "--stub", "--prompt", "What is LoRA?"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["token_count"] > 0
    assert report["tokenizer"] == "whitespace"
    assert main(["tokenize", "--stub", "--prompt", "  "]) == 1
