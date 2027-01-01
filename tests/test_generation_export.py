from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from kiln.cli import main
from kiln.firings import get_firing, load_firings, record_firing
from kiln.generation_export import export_generation, render_generation_export, snapshot_generation
from kiln.serve import build_stub_app


def _save(path: Path) -> dict:
    return record_firing(
        prompt="Explain what a hash map is.",
        view="both",
        base_text="base hash map",
        adapter_text="adapter hash map",
        request_id="req-export",
        settings={
            "temperature": 0.2,
            "max_tokens": 16,
            "top_p": 1.0,
            "repetition_penalty": 1.2,
            "min_tokens": 0,
            "no_repeat_ngram_size": 0,
            "seed": None,
            "stop": ["### Instruction:"],
        },
        path=path,
    )


def test_snapshot_and_render_include_prompt_settings_and_output(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    row = _save(path)
    snapshot = snapshot_generation(row["id"], path=path)
    assert snapshot["prompt"] == "Explain what a hash map is."
    assert snapshot["settings"]["temperature"] == 0.2
    assert snapshot["base_text"] == "base hash map"
    assert snapshot["adapter_text"] == "adapter hash map"
    markdown = render_generation_export(snapshot, "md")
    assert "Explain what a hash map is." in markdown
    assert "Temperature: 0.2" in markdown
    assert "adapter hash map" in markdown
    csv_text = render_generation_export(snapshot, "csv")
    assert "base hash map" in csv_text
    assert "max_tokens" in csv_text
    payload = json.loads(render_generation_export(snapshot, "json"))
    assert payload["id"] == row["id"]


def test_export_generation_rejects_missing_and_bad_format(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    row = _save(path)
    try:
        snapshot_generation("missing", path=path)
    except KeyError as exc:
        assert exc.args[0] == "missing"
    else:
        raise AssertionError("expected missing firing to fail")
    try:
        export_generation(row["id"], "xml", path=path)
    except ValueError as exc:
        assert "format must be" in str(exc)
    else:
        raise AssertionError("expected bad format to fail")


def test_generation_export_endpoint(tmp_path: Path, monkeypatch) -> None:
    from kiln import firings, generation_export, serve

    path = tmp_path / "history.json"
    monkeypatch.setattr(firings, "DEFAULT_FIRINGS", path)
    monkeypatch.setattr(serve, "load_firings", lambda: load_firings(path))
    monkeypatch.setattr(serve, "get_firing", lambda firing_id: get_firing(firing_id, path))
    monkeypatch.setattr(
        generation_export,
        "get_firing",
        lambda firing_id, path=None: get_firing(firing_id, path or tmp_path / "history.json"),
    )
    monkeypatch.setattr(
        serve,
        "export_generation",
        lambda firing_id, fmt="json": export_generation(firing_id, fmt, path=path),
    )
    row = _save(path)
    client = TestClient(build_stub_app())
    markdown = client.get(f"/history/{row['id']}/export", params={"format": "md"})
    assert markdown.status_code == 200
    assert "text/markdown" in markdown.headers["content-type"]
    assert "Explain what a hash map is." in markdown.text
    assert "adapter hash map" in markdown.text
    csv_response = client.get(f"/history/{row['id']}/export", params={"format": "csv"})
    assert csv_response.status_code == 200
    assert "text/csv" in csv_response.headers["content-type"]
    missing = client.get("/history/nope/export")
    assert missing.status_code == 404
    bad = client.get(f"/history/{row['id']}/export", params={"format": "xml"})
    assert bad.status_code == 422


def test_index_exposes_generation_export() -> None:
    client = TestClient(build_stub_app())
    page = client.get("/")
    assert "export-generation" in page.text
    assert "Export a saved generation" in page.text
    script = client.get("/ui/app.js")
    assert "/export" in script.text
    assert "exportGeneration" in script.text


def test_history_cli_exports_one_firing(tmp_path: Path, monkeypatch, capsys) -> None:
    from kiln import cli, firings, generation_export

    path = tmp_path / "history.json"
    monkeypatch.setattr(firings, "DEFAULT_FIRINGS", path)
    monkeypatch.setattr(cli, "load_firings", lambda: load_firings(path))
    monkeypatch.setattr(cli, "get_firing", lambda firing_id: get_firing(firing_id, path))
    monkeypatch.setattr(
        generation_export,
        "get_firing",
        lambda firing_id, path=None: get_firing(firing_id, path or tmp_path / "history.json"),
    )
    monkeypatch.setattr(
        cli,
        "write_generation_export",
        lambda firing_id, fmt, output: generation_export.write_generation_export(
            firing_id, fmt, output, path=path
        ),
    )
    row = _save(path)
    output = tmp_path / "generation.md"
    assert main(["history", "--id", row["id"], "--export", "--format", "md", "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["id"] == row["id"]
    assert "Explain what a hash map is." in output.read_text(encoding="utf-8")
    assert main(["history", "--export"]) == 1
    assert main(["history", "--id", "missing", "--export"]) == 1
