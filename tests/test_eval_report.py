from __future__ import annotations

from kiln.evaluate import _render_report
from kiln.metrics import score_completion


def test_eval_report_includes_losses_and_prompts() -> None:
    markdown = _render_report(
        {
            "model_name": "sshleifer/tiny-gpt2",
            "adapter_dir": "checkpoints/smoke",
            "val_examples": 32,
            "base_val_loss": 10.823907,
            "adapter_val_loss": 10.823889,
            "delta_val_loss": -0.000018,
            "base_val_perplexity": 50.2,
            "adapter_val_perplexity": 50.1,
            "val_generate": 2,
            "base_overlap_metrics": {"exact_match": 0.0, "token_f1": 0.1, "lcs_f1": 0.12},
            "adapter_overlap_metrics": {"exact_match": 0.0, "token_f1": 0.2, "lcs_f1": 0.22},
            "max_new_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "repetition_penalty": 1.2,
            "stop": ["### Instruction:", "\n\n"],
            "base_text_metrics": {
                "distinct_1": 0.5,
                "distinct_2": 0.4,
                "repetition_rate": 0.5,
                "completion_length": 4,
            },
            "adapter_text_metrics": {
                "distinct_1": 0.8,
                "distinct_2": 0.7,
                "repetition_rate": 0.2,
                "completion_length": 5,
            },
            "generations": [
                {
                    "prompt": "What is LoRA?",
                    "base": "base text",
                    "adapter": "adapter text",
                    "base_metrics": score_completion("base text"),
                    "adapter_metrics": score_completion("adapter text"),
                }
            ],
        }
    )
    assert "Base validation loss: 10.823907" in markdown
    assert "Adapter validation loss: 10.823889" in markdown
    assert "What is LoRA?" in markdown
    assert "CPU LoRA run" in markdown
    assert "Distinct-1" in markdown
    assert "repetition_penalty=1.2" in markdown
    assert "Generation metrics" in markdown
    assert "Held-out overlap" in markdown
    assert "Base validation perplexity: 50.2" in markdown
    assert "Token F1" in markdown
