from __future__ import annotations

import pytest

from kiln.generate import (
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_STOP,
    GenerationRequest,
    StubGenerator,
    cut_at_stop,
    holdback_len,
    match_stop,
    normalize_stop,
)


def test_generation_request_defaults_reduce_loops() -> None:
    request = GenerationRequest(prompt="What is LoRA?")
    assert request.repetition_penalty == DEFAULT_REPETITION_PENALTY
    assert request.repetition_penalty == pytest.approx(1.2)
    assert request.stop == DEFAULT_STOP
    assert "### Instruction:" in request.stop
    assert "\n\n" in request.stop


def test_normalize_stop_drops_empty_strings() -> None:
    assert normalize_stop(["### Instruction:", "", "\n\n"]) == ("### Instruction:", "\n\n")
    assert normalize_stop([]) == ()
    assert normalize_stop(None) == DEFAULT_STOP


def test_cut_at_stop_trims_second_instruction_and_blank_line() -> None:
    text, hit = cut_at_stop("A hash map stores keys.\n\n### Instruction:\nMore", DEFAULT_STOP)
    assert hit is True
    assert text == "A hash map stores keys."
    kept, missed = cut_at_stop("A hash map stores keys.", DEFAULT_STOP)
    assert missed is False
    assert kept == "A hash map stores keys."


def test_holdback_keeps_partial_stop_prefix() -> None:
    assert holdback_len("answer\n", ("\n\n",)) == 1
    assert holdback_len("see ### Inst", ("### Instruction:",)) == len("### Inst")
    assert holdback_len("done.", DEFAULT_STOP) == 0


def test_stub_generator_honors_decode_fields_and_stops() -> None:
    generator = StubGenerator()
    text = generator.generate(
        GenerationRequest(
            prompt="Explain attention.",
            max_tokens=12,
            temperature=0.4,
            variant="adapter",
            top_p=0.85,
            repetition_penalty=1.25,
            stop=("### Instruction:",),
        )
    )
    assert text.startswith("[adapter]")
    assert "Explain attention." in text
    assert "top_p=0.85" in text
    assert "rp=1.25" in text
    assert "AFTER-STOP" not in text
    assert "### Instruction:" not in text


def test_generation_request_rejects_bad_top_p() -> None:
    with pytest.raises(ValueError, match="top_p"):
        GenerationRequest(prompt="What is LoRA?", top_p=1.4)


def test_generation_request_rejects_min_tokens_above_max() -> None:
    with pytest.raises(ValueError, match="min_tokens"):
        GenerationRequest(prompt="What is LoRA?", max_tokens=8, min_tokens=12)


def test_match_stop_reports_the_sequence_that_hit() -> None:
    text, hit = match_stop("A hash map stores keys. END leftover", ("END", "### Instruction:"))
    assert text == "A hash map stores keys. "
    assert hit == "END"
    missed, none = match_stop("A hash map stores keys.", ("END",))
    assert missed == "A hash map stores keys."
    assert none is None


def test_stub_complete_reports_custom_stop_hit() -> None:
    generator = StubGenerator()
    result = generator.complete(
        GenerationRequest(
            prompt="Explain attention.",
            max_tokens=12,
            temperature=0.0,
            variant="adapter",
            stop=("CUSTOM-STOP",),
        )
    )
    assert result["stopped"] is True
    assert result["stop_hit"] == "CUSTOM-STOP"
    assert "AFTER-STOP" not in result["text"]
    assert "CUSTOM-STOP" not in result["text"]
    open_ended = generator.complete(
        GenerationRequest(
            prompt="Explain attention.",
            temperature=0.0,
            variant="base",
            stop=(),
        )
    )
    assert open_ended["stopped"] is False
    assert open_ended["stop_hit"] is None


def test_stub_generator_echoes_seed_and_ngram_controls() -> None:
    generator = StubGenerator()
    text = generator.generate(
        GenerationRequest(
            prompt="Explain attention.",
            max_tokens=12,
            temperature=0.0,
            variant="base",
            seed=17,
            no_repeat_ngram_size=3,
            min_tokens=4,
            stop=(),
        )
    )
    assert "seed=17" in text
    assert "ngram=3" in text
    assert "min=4" in text
