from __future__ import annotations

from fastapi.testclient import TestClient

from kiln.serve import build_stub_app, create_app


def test_index_serves_workshop_ui() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "kiln" in response.text
    assert "both chambers" in response.text.lower() or "Fire both chambers" in response.text


def test_templates_list_and_render() -> None:
    client = TestClient(build_stub_app())
    listed = client.get("/templates")
    assert listed.status_code == 200
    ids = [item["id"] for item in listed.json()["templates"]]
    assert "explain-topic" in ids
    rendered = client.post(
        "/templates/render",
        json={"id": "explain-topic", "fields": {"topic": "a hash map"}},
    )
    assert rendered.status_code == 200
    assert rendered.json()["prompt"] == "Explain a hash map in plain language."
    missing = client.post("/templates/render", json={"id": "explain-topic", "fields": {}})
    assert missing.status_code == 400
    unknown = client.post("/templates/render", json={"id": "nope", "fields": {}})
    assert unknown.status_code == 404


def test_health_endpoint() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["adapter_loaded"] is True
    assert payload["ready"] is True


def test_ready_is_unavailable_without_a_generator() -> None:
    client = TestClient(create_app(None))
    response = client.get("/ready")
    assert response.status_code == 503


def test_ready_and_metrics_endpoints() -> None:
    client = TestClient(build_stub_app())
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True
    before = client.get("/metrics").json()
    generated = client.post(
        "/generate",
        json={"prompt": "What is LoRA?", "variant": "base", "stream": False, "stop": []},
    )
    assert generated.status_code == 200
    payload = generated.json()
    assert payload["request_id"]
    assert payload["latency_ms"] >= 0
    assert payload["completion_tokens"] > 0
    assert generated.headers["x-request-id"] == payload["request_id"]
    after = client.get("/metrics").json()
    assert after["generate_calls"] == before["generate_calls"] + 1
    assert after["last_request_id"] == payload["request_id"]
    assert after["generator_loaded"] is True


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
        request_id = response.headers.get("x-request-id")
        body = "".join(response.iter_text())
    assert request_id
    assert "[adapter]" in body
    assert "LoRA" in body


def test_generate_rejects_empty_prompt() -> None:
    client = TestClient(build_stub_app())
    response = client.post("/generate", json={"prompt": ""})
    assert response.status_code == 422


def test_generate_accepts_decode_controls() -> None:
    client = TestClient(build_stub_app())
    response = client.post(
        "/generate",
        json={
            "prompt": "Explain what a hash map is.",
            "max_tokens": 16,
            "temperature": 0.2,
            "variant": "base",
            "stream": False,
            "top_k": 20,
            "top_p": 0.9,
            "repetition_penalty": 1.2,
            "stop": ["### Instruction:"],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["top_p"] == 0.9
    assert payload["repetition_penalty"] == 1.2
    assert payload["top_k"] == 20
    assert payload["stop"] == ["### Instruction:"]
    assert payload["stopped"] is True
    assert payload["stop_hit"] == "### Instruction:"
    assert "top_p=0.9" in payload["text"]
    assert "rp=1.2" in payload["text"]


def test_generate_accepts_seed_ngram_and_min_tokens() -> None:
    client = TestClient(build_stub_app())
    response = client.post(
        "/generate",
        json={
            "prompt": "What is LoRA?",
            "variant": "adapter",
            "max_tokens": 16,
            "temperature": 0.0,
            "seed": 17,
            "no_repeat_ngram_size": 3,
            "min_tokens": 4,
            "stop": [],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["seed"] == 17
    assert payload["no_repeat_ngram_size"] == 3
    assert payload["min_tokens"] == 4
    assert "seed=17" in payload["text"]
    assert "ngram=3" in payload["text"]
    assert payload["stopped"] is False
    assert payload["stop_hit"] is None
    assert "AFTER-STOP" not in payload["text"]
    assert "### Instruction:" not in payload["text"]


def test_generate_accepts_custom_stop_and_reports_hit() -> None:
    client = TestClient(build_stub_app())
    response = client.post(
        "/generate",
        json={
            "prompt": "What is LoRA?",
            "variant": "adapter",
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
            "stop": ["CUSTOM-STOP"],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["stop"] == ["CUSTOM-STOP"]
    assert payload["stopped"] is True
    assert payload["stop_hit"] == "CUSTOM-STOP"
    assert "CUSTOM-STOP" not in payload["text"]
    assert "AFTER-STOP" not in payload["text"]


def test_generate_rejects_invalid_top_p() -> None:
    client = TestClient(build_stub_app())
    response = client.post(
        "/generate",
        json={"prompt": "What is LoRA?", "top_p": 1.5},
    )
    assert response.status_code == 422


def test_index_exposes_decode_controls() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "repetition-penalty" in response.text
    assert "top-p" in response.text
    assert "Stop sequences" in response.text
    assert "stop-custom" in response.text
    assert "no-repeat-ngram" in response.text
    assert "min-tokens" in response.text
    assert 'id="seed"' in response.text


def test_dataset_endpoint_reports_bundled_quality() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/dataset")
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 160
    assert payload["ok"] is True
    assert payload["card"] == "data/CARD.md"


def test_eval_endpoint_missing_metrics_is_404(tmp_path, monkeypatch) -> None:
    from kiln import serve

    monkeypatch.setattr(serve, "DEFAULT_METRICS", tmp_path / "missing.json")
    client = TestClient(build_stub_app())
    response = client.get("/eval")
    assert response.status_code == 404


def test_eval_endpoint_returns_snapshot(tmp_path, monkeypatch) -> None:
    from kiln import serve

    path = tmp_path / "eval_metrics.json"
    path.write_text(
        '{"model_name":"distilgpt2","base_val_loss":4.5,"adapter_val_loss":4.1,"delta_val_loss":-0.4}',
        encoding="utf-8",
    )
    monkeypatch.setattr(serve, "DEFAULT_METRICS", path)
    client = TestClient(build_stub_app())
    response = client.get("/eval")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_name"] == "distilgpt2"
    assert payload["adapter_val_loss"] == 4.1


def test_prompts_returns_eval_suite() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/prompts")
    assert response.status_code == 200
    payload = response.json()
    assert "Explain what a hash map is." in payload["prompts"]
    assert "What is LoRA?" in payload["prompts"]
    assert len(payload["prompts"]) == 8


def test_index_exposes_workshop_polish() -> None:
    client = TestClient(build_stub_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "presets" in response.text
    assert "Copy" in response.text
    assert "decode-used" in response.text
    assert "metrics-base" in response.text
    assert "metrics-adapter" in response.text
    assert "dataset-summary" in response.text
    assert "eval-summary" in response.text
    assert "history-list" in response.text
    assert "Firing history" in response.text
    script = client.get("/ui/app.js")
    assert script.status_code == 200
    assert "scrollIntoView" in script.text
