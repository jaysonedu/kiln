from __future__ import annotations

import pytest

from kiln.generate import GenerationRequest, Generator


@pytest.mark.download
def test_tiny_gpt2_base_generate_returns_text() -> None:
    generator = Generator(model_name="sshleifer/tiny-gpt2", adapter_dir=None)
    text = generator.generate(
        GenerationRequest(
            prompt="Explain what a hash map is.",
            max_tokens=8,
            temperature=0.0,
            variant="base",
        )
    )
    assert isinstance(text, str)
    health = generator.health()
    assert health["adapter_loaded"] is False
    assert health["device"] == "cpu"
