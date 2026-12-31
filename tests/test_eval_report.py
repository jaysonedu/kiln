from __future__ import annotations

from kiln.evaluate import _render_report


def test_eval_report_includes_losses_and_prompts() -> None:
    markdown = _render_report(
        {
            "model_name": "sshleifer/tiny-gpt2",
            "adapter_dir": "checkpoints/smoke",
            "val_examples": 32,
            "base_val_loss": 10.823907,
            "adapter_val_loss": 10.823889,
            "delta_val_loss": -0.000018,
            "max_new_tokens": 16,
            "temperature": 0.0,
            "generations": [
                {
                    "prompt": "What is LoRA?",
                    "base": "base text",
                    "adapter": "adapter text",
                }
            ],
        }
    )
    assert "Base validation loss: 10.823907" in markdown
    assert "Adapter validation loss: 10.823889" in markdown
    assert "What is LoRA?" in markdown
    assert "toy checkpoint" in markdown
