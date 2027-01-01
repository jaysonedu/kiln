from __future__ import annotations

from fastapi.testclient import TestClient

from kiln.serve import ServeStats, build_stub_app


def test_serve_stats_keeps_recent_requests() -> None:
    stats = ServeStats()
    for index in range(22):
        stats.record(
            request_id=f"id-{index}",
            prompt=f"prompt {index}",
            variant="adapter",
            stream=False,
            latency_ms=float(index),
            completion_tokens=index + 1,
        )
    assert len(stats.recent) == 20
    assert stats.recent[0]["request_id"] == "id-21"
    assert stats.last_request_id == "id-21"
    assert stats.recent[-1]["request_id"] == "id-2"


def test_serve_log_records_generate_latency_and_tokens() -> None:
    client = TestClient(build_stub_app())
    empty = client.get("/serve/log")
    assert empty.status_code == 200
    assert empty.json()["count"] == 0
    generated = client.post(
        "/generate",
        json={"prompt": "What is LoRA?", "variant": "base", "stream": False, "stop": []},
    )
    assert generated.status_code == 200
    payload = generated.json()
    logged = client.get("/serve/log").json()
    assert logged["count"] == 1
    row = logged["requests"][0]
    assert row["request_id"] == payload["request_id"]
    assert row["prompt"] == "What is LoRA?"
    assert row["variant"] == "base"
    assert row["stream"] is False
    assert row["latency_ms"] >= 0
    assert row["completion_tokens"] == payload["completion_tokens"]
    assert row["completion_tokens"] > 0


def test_serve_log_records_streamed_generate() -> None:
    client = TestClient(build_stub_app())
    with client.stream(
        "POST",
        "/generate",
        json={"prompt": "Explain what a hash map is.", "variant": "adapter", "stream": True, "stop": []},
    ) as response:
        assert response.status_code == 200
        request_id = response.headers.get("x-request-id")
        body = "".join(response.iter_text())
    logged = client.get("/serve/log").json()
    assert logged["count"] == 1
    row = logged["requests"][0]
    assert row["request_id"] == request_id
    assert row["stream"] is True
    assert row["variant"] == "adapter"
    assert row["completion_tokens"] == len(body.split())
    assert row["latency_ms"] >= 0


def test_index_exposes_serve_log() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert "serve-log" in response.text
    script = client.get("/ui/app.js")
    assert "/serve/log" in script.text
