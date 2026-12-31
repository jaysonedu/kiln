# kiln

LoRA fine-tune, evaluate, and serve a small open language model on CPU.

[![CI](https://github.com/jaysonedu/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/jaysonedu/kiln/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-c45c26.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3c2a21.svg)](https://www.python.org/)

**kiln** is a compact ML engineering project: prepare an original instruction dataset, fine-tune a tiny GPT-2 with LoRA, compare base vs adapted generations, and serve both through a FastAPI endpoint and a side-by-side workshop UI.

The default model is [`sshleifer/tiny-gpt2`](https://huggingface.co/sshleifer/tiny-gpt2). It will not become a strong chatbot. The portfolio value is the pipeline: data formatting, parameter-efficient training, honest evaluation, and serving.

Author: Jason Q. Qin ([jaysonedu](https://github.com/jaysonedu))

## Problem

Full fine-tuning of even a small language model updates every weight and is awkward to ship. Reviewers of an ML SWE portfolio want to see the rest of the loop: a dataset you can inspect, a training config you can rerun on CPU, an eval that does not hide weak outputs, and an API that can switch between the base model and the adapter.

kiln keeps that loop small enough to run on a laptop with no NVIDIA GPU.

## Architecture

![kiln pipeline](docs/architecture.svg)

```
JSONL instructions  ->  prepare (format, split, tokenize stats)
                    ->  LoRA train (PEFT on tiny-gpt2 / distilgpt2)
                    ->  evaluate (val loss + prompt suite)
                    ->  serve (FastAPI + side-by-side UI)
```

Design notes: [docs/design.md](docs/design.md).

## Quick start

Python 3.12 is required. Commands below assume the repository root. No Hugging Face API key is required.

### PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m kiln prepare
python -m kiln train --config configs/smoke.yaml
python -m kiln evaluate --config configs/smoke.yaml
python -m kiln serve --config configs/smoke.yaml --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). If that port is taken, pass another `--port`.

### bash

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m kiln prepare
python -m kiln train --config configs/smoke.yaml
python -m kiln evaluate --config configs/smoke.yaml
python -m kiln serve --config configs/smoke.yaml --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). If that port is taken, pass another `--port`.

A documented demo train uses `configs/demo.yaml`. `configs/demo-distilgpt2.yaml` is an optional longer CPU run on ungated `distilgpt2`.

One-off generation:

```powershell
python -m kiln generate --config configs/demo.yaml --prompt "What is LoRA?" --variant adapter --temperature 0
```

## CLI

```text
python -m kiln prepare
python -m kiln train --config configs/smoke.yaml
python -m kiln evaluate --config configs/demo.yaml
python -m kiln serve --config configs/demo.yaml
python -m kiln generate --prompt "Explain what a hash map is."
```

## API

- `GET /health` reports model name, device, and whether an adapter loaded.
- `POST /generate` accepts `prompt`, `max_tokens`, `temperature`, `variant` (`base` or `adapter`), and `stream`.

```powershell
curl -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d "{\"prompt\":\"What is LoRA?\",\"variant\":\"base\",\"max_tokens\":24,\"temperature\":0}"
```

## Docker

```powershell
docker build -t kiln .
docker run --rm -p 8000:8000 -v ${PWD}/checkpoints:/app/checkpoints kiln
```

Train on the host first if you want the adapter chamber to load `checkpoints/demo`.

## Results

These numbers come from a real CPU run on this machine, not from a hoped-for demo.

Dataset after `prepare` with `sshleifer/tiny-gpt2`:

| Split | Examples | Min tokens | Median | Max | Truncated at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 128 | 39 | 51.0 | 68 | 0 |
| Val | 32 | 44 | 51.0 | 73 | 0 |

Demo train (`configs/demo.yaml`, rank 8, alpha 16, 80 steps, CPU):

| Metric | Value |
| --- | ---: |
| Trainable parameters | 352 / 103,066 (0.34%) |
| Train runtime | 6.03 s |
| Train loss | 10.8255 |
| Trainer eval loss | 10.8239 |

Held-out comparison after that demo train (`python -m kiln evaluate --config configs/demo.yaml`, greedy decode, 32 new tokens):

| Model | Validation loss |
| --- | ---: |
| Base tiny-gpt2 | 10.823907 |
| LoRA adapter | 10.823889 |
| Adapter minus base | -0.000018 |

The loss barely moved. Greedy generations on the fixed prompt suite stayed repetitive (`factors factors…`, `stairs stairs…`) for both chambers. That is the expected result for a randomly initialized tiny checkpoint with hidden size 2. The report in [artifacts/eval_report.md](artifacts/eval_report.md) keeps the actual samples.

Smoke train (`configs/smoke.yaml`, 8 steps) is for tests and first-run checks. It also left greedy samples unchanged.

## Design notes

- LoRA trains a small set of adapter weights instead of the full backbone.
- The instruction set is original, bundled under `data/`, and written in a concise study-tutor voice.
- Evaluation reports validation loss for the base model and the adapter, plus a fixed prompt suite with side-by-side generations.
- Serving exposes `GET /health` and `POST /generate` for the base model and the adapter.
- The workshop UI fires the same prompt at both chambers and streams tokens as they arrive.

Details: [docs/design.md](docs/design.md).

## Limitations

- `tiny-gpt2` is a randomly initialized toy checkpoint. Expect noisy, repetitive text even after LoRA.
- CPU training is for smoke and demo runs, not production quality.
- No gated Hugging Face models and no API keys are required.
- The bundled dataset is small by design so a reviewer can read every example.
- Checkpoints stay out of git. Re-run `train` to recreate an adapter.

## Layout

```text
kiln/
  configs/          training YAML
  data/             original JSONL instructions
  docs/             design notes and diagram
  src/kiln/         package and CLI
  tests/            unit and smoke tests
  ui/               workshop front end
  artifacts/        eval reports
```

## License

MIT. See [LICENSE](LICENSE).
