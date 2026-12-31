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

```
JSONL instructions  ->  prepare (format, split, tokenize stats)
                    ->  LoRA train (PEFT on tiny-gpt2 / distilgpt2)
                    ->  evaluate (val loss + prompt suite)
                    ->  serve (FastAPI + side-by-side UI)
```

A fuller diagram and design notes live in [docs/design.md](docs/design.md).

## Quick start

Python 3.12 is required. Commands below assume the repository root.

### PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m kiln prepare
python -m kiln train --config configs/smoke.yaml
python -m kiln evaluate --config configs/smoke.yaml
python -m kiln serve --host 127.0.0.1 --port 8000
```

### bash

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m kiln prepare
python -m kiln train --config configs/smoke.yaml
python -m kiln evaluate --config configs/smoke.yaml
python -m kiln serve --host 127.0.0.1 --port 8000
```

A short demo train uses `configs/demo.yaml`. See later sections once training lands.

## CLI

```text
python -m kiln prepare
python -m kiln train
python -m kiln evaluate
python -m kiln serve
python -m kiln generate
```

## Results

Eval numbers will be recorded here after a real CPU run. Metrics will not be invented.

## Design notes

- LoRA trains a small set of adapter weights instead of the full backbone.
- The instruction set is original, bundled under `data/`, and written in a concise study-tutor voice.
- Evaluation reports validation loss for the base model and the adapter, plus a fixed prompt suite with side-by-side generations.
- Serving exposes `GET /health` and `POST /generate` for the base model and the adapter.

Details: [docs/design.md](docs/design.md).

## Limitations

- `tiny-gpt2` is a randomly initialized toy checkpoint. Expect noisy, repetitive text even after LoRA.
- CPU training is for smoke and demo runs, not production quality.
- No gated Hugging Face models and no API keys are required.
- The bundled dataset is small by design so a reviewer can read every example.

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
