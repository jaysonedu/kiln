from __future__ import annotations

from fastapi.testclient import TestClient

from kiln.serve import build_stub_app


def test_index_serves_workshop_ui() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "kiln" in response.text
    assert "both chambers" in response.text.lower() or "Fire both chambers" in response.text


def test_health_endpoint() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["adapter_loaded"] is True


def test_generate_returns_stub_text() -> None:
    client = TestClient(build_stub_app())
    response = client.post(
        "/generate",
        json={
            "prompt": "Explain what a hash map is.",
            "max_tokens": 16,
            "temperature": 0.2,
            "variant": "base",
            "stream": False,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["variant"] == "base"
    assert "hash map" in payload["text"]
    assert payload["text"].startswith("[base]")


def test_generate_stream_yields_chunks() -> None:
    client = TestClient(build_stub_app())
    with client.stream(
        "POST",
        "/generate",
        json={"prompt": "What is LoRA?", "variant": "adapter", "stream": True},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    assert "[adapter]" in body
    assert "LoRA" in body


def test_generate_rejects_empty_prompt() -> None:
    client = TestClient(build_stub_app())
    response = client.post("/generate", json={"prompt": ""})
    assert response.status_code == 422
