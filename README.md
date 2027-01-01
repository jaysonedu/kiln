# kiln

LoRA fine-tune, evaluate, and serve a small open language model on CPU.

[![CI](https://github.com/jaysonedu/kiln/actions/workflows/ci.yml/badge.svg)](https://github.com/jaysonedu/kiln/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-c45c26.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3c2a21.svg)](https://www.python.org/)

**kiln** is a compact ML engineering project: prepare an original instruction dataset, fine-tune a small GPT-2 with LoRA, compare base vs adapted generations, and serve both through a FastAPI endpoint and a side-by-side workshop UI.

The documented demo model is ungated [`distilgpt2`](https://huggingface.co/distilgpt2). Smoke tests still use [`sshleifer/tiny-gpt2`](https://huggingface.co/sshleifer/tiny-gpt2). A short CPU LoRA run will not make a strong chatbot. The portfolio value is the pipeline: data formatting, parameter-efficient training, honest evaluation, and serving.

Author: Jason Q. Qin ([jaysonedu](https://github.com/jaysonedu))

## Problem

Full fine-tuning of even a small language model updates every weight and is awkward to ship. Reviewers of an ML SWE portfolio want to see the rest of the loop: a dataset you can inspect, a training config you can rerun on CPU, an eval that does not hide weak outputs, and an API that can switch between the base model and the adapter.

kiln keeps that loop small enough to run on a laptop with no NVIDIA GPU.

## Architecture

![kiln pipeline](docs/architecture.svg)

```
JSONL instructions  ->  inspect (duplicates, length, prompt mix)
                    ->  prepare (format, split, tokenize stats)
                    ->  LoRA train (PEFT on distilgpt2; tiny-gpt2 for smoke tests)
                    ->  evaluate (val loss, prompt suite, text metrics, held-out overlap)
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
python -m kiln inspect
python -m kiln prepare --model-name distilgpt2
python -m kiln train --config configs/demo.yaml
python -m kiln evaluate --config configs/demo.yaml
python -m kiln serve --config configs/demo.yaml --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). If that port is taken, pass another `--port`.

![kiln workshop UI](docs/images/workshop.png)

### bash

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m kiln inspect
python -m kiln prepare --model-name distilgpt2
python -m kiln train --config configs/demo.yaml
python -m kiln evaluate --config configs/demo.yaml
python -m kiln serve --config configs/demo.yaml --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). If that port is taken, pass another `--port`.

`configs/smoke.yaml` stays on tiny-gpt2 for tests and first-run checks. `configs/demo-distilgpt2.yaml` is an alias of the documented demo.

One-off generation:

```powershell
python -m kiln generate --config configs/demo.yaml --prompt "What is LoRA?" --variant adapter --temperature 0 --repetition-penalty 1.2
```

## CLI

```text
python -m kiln inspect
python -m kiln preview --limit 4
python -m kiln prepare --model-name distilgpt2
python -m kiln task
python -m kiln task --build
python -m kiln task-score --predictions predictions.jsonl --split test
python -m kiln task-bench --train
python -m kiln train --config configs/demo.yaml
python -m kiln runs --config configs/demo.yaml
python -m kiln log
python -m kiln checkpoints
python -m kiln notes --adapter demo
python -m kiln notes --adapter demo --text "CPU demo on distilgpt2."
python -m kiln summary --config configs/demo.yaml --adapter demo
python -m kiln evaluate --config configs/demo.yaml --adapter demo --stop "### Instruction:"
python -m kiln serve --config configs/demo.yaml --adapter demo
python -m kiln generate --config configs/demo.yaml --adapter demo --prompt "Explain what a hash map is."
python -m kiln tokenize --stub --prompt "Explain what a hash map is."
python -m kiln presets
python -m kiln presets --save "greedy demo" --temperature 0 --max-tokens 24
python -m kiln presets --load "greedy demo"
python -m kiln templates
python -m kiln templates --id explain-topic --field topic="a hash map"
python -m kiln variables --set topic="a hash map"
python -m kiln variables --prompt "Explain {topic}."
python -m kiln search --query "hash map"
python -m kiln search --query "explain-topic" --load
python -m kiln history
python -m kiln history --id abc123def456
python -m kiln history --left abc123def456 --right def456abc123
python -m kiln history --id abc123def456 --export --format md
python -m kiln suite
python -m kiln suite --prompt "What is LoRA?" --prompt "What is a kiln?"
python -m kiln suite --run --stub
python -m kiln cases
python -m kiln cases --id suite-1
python -m kiln batch --stub --input data/batch_prompts.jsonl --output artifacts/batch.jsonl --stop "### Instruction:"
python -m kiln compare --input artifacts/batch.jsonl --output artifacts/compare.json
python -m kiln export --format csv --output artifacts/eval_export.csv
```

## API

- `GET /health` reports model name, device, and whether an adapter loaded.
- `GET /checkpoints` lists saved adapters under `checkpoints/`, including a short note when one is saved. `POST /checkpoints/load` switches the running generator to one of those adapters for later generate calls. `GET /checkpoints/note?id=` and `PUT /checkpoints/note` read and write that note.
- `GET /ready` reports whether a generator is loaded.
- `GET /metrics` reports request counts, generate calls, last latency, and the last request id.
- `GET /serve/log` lists recent generate requests with latency and whitespace token counts.
- `GET /prompts` returns the current eval suite. `PUT /prompts` saves an edited suite of up to 8 prompts. `POST /prompts/reset` restores the bundled defaults. `POST /eval/run` generates that suite on both chambers and writes the last eval snapshot.
- `GET /templates` lists named prompt templates. `POST /templates/render` fills one template and returns the instruction text.
- `GET /variables` returns saved prompt values and any `{named}` slots in an optional prompt. `PUT /variables` stores values for reuse. `POST /variables/fill` fills those slots before generation. `python -m kiln variables` lists, saves, or fills the same values.
- `GET /search?q=` searches saved templates and recent prompts. Generate calls remember the prompt for later searches.
- `GET /history` lists saved workshop and CLI generations. `GET /history/{id}` reopens one firing with the stored prompt and chamber texts. `GET /history/{id}/export?format=json|md|csv` downloads that firing, including the prompt, decode settings, and chamber outputs. `GET /history/compare?left=&right=` compares two saved firings side by side, including prompt, decode settings, and output. `POST /history` saves a firing. `python -m kiln history` uses the same file. `--export --id` writes one saved generation.
- `GET /summary` returns the active adapter run summary: dataset quality, train settings, last eval, and serve status.
- `GET /train/log` returns the latest training log: train and eval loss rows from `loss_history.json`. `python -m kiln log` prints the same record.
- `GET /task` describes the focused task, its splits, and the leakage check. `GET /task/results` returns the latest local `task-bench` run, or the recorded run when there is none.
- `GET /dataset` returns tokenizer-free quality stats for the bundled instruction file.
- `GET /dataset/preview` shows training examples and the train and eval split that `prepare` would write, before a run.
- `GET /eval` returns the last local eval snapshot when `artifacts/eval_metrics.json` exists.
- `GET /eval/cases` lists cases from that snapshot. `GET /eval/cases/{id}` opens one case with the prompt, expected text, and model output. `python -m kiln cases` uses the same snapshot.
- `GET /eval/export?format=json|md|csv` downloads that snapshot. Missing metrics return 404.
- `GET /decode/presets` lists named decode presets. `PUT /decode/presets` saves the current settings under a name. `DELETE /decode/presets?name=` removes one preset.
- `POST /tokenize` shows how a prompt is formatted and tokenized, including the token count, before generation.
- `POST /generate` accepts `prompt`, `max_tokens`, `min_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `no_repeat_ngram_size`, `seed`, `stop`, `variant` (`base` or `adapter`), and `stream`. Non-stream responses include `stopped` and `stop_hit` when a stop sequence ends the completion.
- `POST /generate/batch` accepts up to 8 prompts and returns one row per prompt for `base`, `adapter`, or `both`.
- `POST /compare` generates both chambers for up to 8 prompts and marks a winner from repetition rate, then distinct-1.

Default demo decoding uses `repetition_penalty=1.2` and stops on a second `### Instruction:` or a blank line. The workshop can add custom stop sequences beside those defaults. `generate`, `evaluate`, and `batch` accept `--stop` and `--no-stop`.

```powershell
curl -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d "{\"prompt\":\"What is LoRA?\",\"variant\":\"base\",\"max_tokens\":24,\"temperature\":0,\"repetition_penalty\":1.2}"
```

## Docker

```powershell
docker build -t kiln .
docker run --rm -p 8000:8000 -v ${PWD}/checkpoints:/app/checkpoints kiln
```

Train on the host first if you want the adapter chamber to load `checkpoints/demo`.

## Focused task

`home-commands` is a narrow synthetic task with one correct answer per input: turn a command such as "Let the heater run at 50 percent in the living room." into `device=heater; room=lounge; level=50`. The [dataset](data/tasks/home-commands/CARD.md) has 480 train, 60 dev, and 120 test commands. Phrasings and answer combinations never cross splits.

Measured with distilgpt2 on the 120 test commands:

| System | Exact match | 95% interval | Field accuracy |
| --- | ---: | ---: | ---: |
| Copy nearest training answer (no model) | 0.0% | 0.0–3.1% | 65.6% |
| Base model, zero-shot | 0.0% | 0.0–3.1% | 0.0% |
| Base model, 8 retrieved examples | 25.8% | 18.8–34.3% | 68.6% |
| LoRA, original recipe | 0.0% | 0.0–3.1% | 57.2% |
| LoRA, original recipe + end token | 11.7% | 7.1–18.6% | 55.0% |
| LoRA, improved recipe | 100% | 96.9–100% | 100% |

The improved recipe (`configs/task-recipe.yaml`) sees the same 640 examples as the original and also trains in about 30 seconds on 4 CPU cores. It adds an end-of-answer token (`append_eos`), raises LoRA rank to 16, adapts more modules, and uses a higher learning rate with a cosine schedule (`lr_scheduler`). It scored 100% on all three seeds tried.

For the command above, the few-shot baseline answered `device=speaker; room=lounge; level=45`, the original recipe answered `device=heater; room=heater; level=50; level=50; ...`, and the improved recipe answered correctly.

This is an easy, saturated task that a hand-written parser could also solve, and the test set has only five phrasings. The result shows the pipeline learns a narrow format. It does not carry over to open-ended chat. Full protocol and caveats: [docs/results/home-commands.md](docs/results/home-commands.md).

```bash
python -m kiln task-bench --train   # about two minutes; writes artifacts/task_results.json
```

The workshop's focused task panel shows this table and steps through each test command. It prefers your local run over the recorded one. "Use as work order" loads a command with the benchmark's greedy decoding; load the `task-recipe` adapter to try it live. The default repetition penalty of 1.2 can corrupt these answers.

## Results

These numbers come from a real CPU run on this machine, not from a hoped-for demo.

Dataset after `prepare --model-name distilgpt2`:

| Split | Examples | Min tokens | Median | Max | Truncated at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 128 | 39 | 51.0 | 68 | 0 |
| Val | 32 | 44 | 51.0 | 73 | 0 |

Demo train (`configs/demo.yaml`, distilgpt2, rank 8, alpha 16, 160 steps, CPU):

| Metric | Value |
| --- | ---: |
| Trainable parameters | 147,456 / 82,060,032 (0.18%) |
| Train runtime | 276.3 s |
| Train loss | 4.508 |

Held-out comparison after that demo train (`python -m kiln evaluate --config configs/demo.yaml`, greedy decode, 48 new tokens, repetition penalty 1.2, stop on a second `### Instruction:` or a blank line):

| Model | Validation loss |
| --- | ---: |
| Base distilgpt2 | 4.54678 |
| LoRA adapter | 4.163233 |
| Adapter minus base | -0.383547 |

Whitespace-token generation metrics on the same prompt suite:

| Variant | Distinct-1 | Distinct-2 | Repetition rate | Mean length |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.981289 | 1.0 | 0.018711 | 38.0 |
| Adapter | 0.972001 | 1.0 | 0.027999 | 40.0 |

The adapter lowered validation loss. The decode defaults cut the most obvious token loops from the earlier greedy run, but the samples are still not reliable tutoring answers after a few minutes of CPU LoRA on a 82M-parameter model. The report in [artifacts/eval_report.md](artifacts/eval_report.md) keeps the actual samples. `evaluate` also writes a local JSON sidecar at `artifacts/eval_metrics.json`, which stays gitignored.

Smoke train (`configs/smoke.yaml`, tiny-gpt2, 8 steps) is for tests and first-run checks.

## Design notes

- LoRA trains a small set of adapter weights instead of the full backbone. The demo config evaluates validation loss every 40 steps and writes `loss_history.json` beside the adapter. `python -m kiln runs` reprints that summary.
- The instruction set is original, bundled under `data/`, and written in a concise study-tutor voice. `inspect` checks duplicates and length before `prepare`. Dataset card: [data/CARD.md](data/CARD.md).
- Evaluation reports validation loss and perplexity for the base model and the adapter, plus a fixed prompt suite with side-by-side generations, reference-free text metrics, and held-out overlap against gold answers (exact match, token F1, LCS F1).
- Serving exposes `GET /health`, `GET /ready`, `GET /metrics`, `GET /prompts`, `GET /checkpoints`, and `POST /generate` for the base model and the adapter. `POST /checkpoints/load` switches the active saved adapter. Non-stream generate responses include `request_id`, `latency_ms`, and `completion_tokens`.
- The workshop UI fires the same prompt at both chambers, streams tokens as they arrive, and shows the decode settings plus live distinct-1 and repetition for each completion. Preview tokens shows the formatted prompt, token list, and token count before a firing. Named decode presets save and restore temperature, max tokens, sampling, and stop settings. A saved-adapter picker lists checkpoints and loads one for generate. Named prompt slots such as `{topic}` can be filled before generation, and those values are reused later. Prompt search finds a saved template or recent prompt and loads the match into the work order. An active-run panel summarizes data, train settings, last eval, and serve status for that adapter. A training-log panel shows the latest train and eval loss rows. Dataset, last-eval, serve-metrics, and firing-history panels sit around the chambers. The dataset panel lists train and eval examples from the current split. A saved firing can be clicked to restore the prompt, decode settings, and chamber outputs. A saved firing can also be exported with its prompt, decode settings, and chamber outputs. Two saved firings can be compared side by side. The suite editor shows the eval prompts, saves edits, and runs eval on the current suite. The last-eval panel lists eval cases; opening one shows the prompt, expected text, and model output. The adapter picker can store a short note beside the selected checkpoint. The serve panel lists recent generate requests with latency and token counts.

Details: [docs/design.md](docs/design.md).

## Limitations

- A short CPU LoRA run on distilgpt2 still produces weak, often off-topic text. Decode controls reduce obvious loops; they do not make a tutor. The demo is the training and serving loop, not chatbot quality.
- `tiny-gpt2` remains the smoke-test backbone because it downloads and trains quickly.
- CPU training is for smoke and demo runs, not production quality.
- No gated Hugging Face models and no API keys are required.
- The bundled dataset is small by design so a reviewer can read every example.
- Checkpoints stay out of git. Re-run `train` to recreate an adapter.

## Layout

```text
kiln/
  configs/          training YAML
  data/             original JSONL instructions and the focused task
  docs/             design notes, diagram, task results, and workshop screenshot
  src/kiln/         package and CLI
  tests/            unit and smoke tests
  ui/               workshop front end
  artifacts/        eval reports
```

## License

MIT. See [LICENSE](LICENSE).
