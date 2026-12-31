# Design notes

kiln is a CPU-only loop for LoRA fine-tuning, evaluation, and serving of a small causal language model.

![kiln pipeline](architecture.svg)

## Why LoRA

Low-Rank Adaptation freezes the pretrained weights and learns a pair of low-rank matrices on selected linear layers. For a portfolio train on CPU that choice matters:

- The optimizer state stays small, so a smoke run finishes in minutes on `sshleifer/tiny-gpt2`.
- The adapter is a few files that serving can load beside the base model.
- A reviewer can compare base vs adapted generations without storing two full checkpoints.

Rank, alpha, learning rate, and step count live in YAML so the same trainer can run a smoke config and a slightly longer demo config.

## Data format

Each line of the bundled JSONL file is one instruction example:

```json
{"id": "kt-001", "instruction": "Explain what a hash map is.", "response": "A hash map stores keys and values..."}
```

`prepare` loads the file, formats a single causal-LM string, writes train and validation splits, tokenizes with the model tokenizer, and reports length statistics (count, min, median, max, and the share of examples that would truncate at the configured max length).

The prompt template is:

```text
### Instruction:
{instruction}

### Response:
{response}
```

Training labels mask the instruction prefix so the loss is computed on the response tokens. The dataset is original study-tutor text written for this repository.

## Eval protocol

Evaluation is intentionally plain:

1. Compute validation loss on the held-out split for the base model and for the LoRA adapter.
2. Run a fixed prompt suite with the same decoding settings on both models.
3. Write `artifacts/eval_report.md` with the losses, the prompts, and the side-by-side generations.

tiny-gpt2 will not produce fluent tutoring after a short CPU train. The report is still useful: it shows whether the adapter moved the loss, whether generations changed, and whether the serving path can load both variants.

Numbers in the README must come from a real run.

## Serving

FastAPI loads the tokenizer and either the base model or the base model plus adapter.

- `GET /health` reports process status and which variants are available.
- `POST /generate` accepts a prompt, `max_tokens`, `temperature`, and a model variant (`base` or `adapter`). Streaming is supported when the client asks for it.

The workshop UI sends the same prompt to both variants and shows the two completions side by side, with controls for chamber (base, adapter, or both) and decoding. FastAPI serves that UI at `/` and the JSON API at `/health` and `/generate`.

## CPU constraints

Default configs use `sshleifer/tiny-gpt2`, a short sequence length, and a small batch size. `distilgpt2` is documented as an optional demo backbone when a longer CPU train is still practical. Training code must not assume CUDA.
