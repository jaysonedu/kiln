# Design notes

kiln is a CPU-only loop for LoRA fine-tuning, evaluation, and serving of a small causal language model.

![kiln pipeline](architecture.svg)

## Why LoRA

Low-Rank Adaptation freezes the pretrained weights and learns a pair of low-rank matrices on selected linear layers. For a portfolio train on CPU that choice matters:

- The optimizer state stays small, so a smoke run finishes quickly on `sshleifer/tiny-gpt2` and the documented demo stays practical on `distilgpt2`.
- The adapter is a few files that serving can load beside the base model.
- A reviewer can compare base vs adapted generations without storing two full checkpoints.

Rank, alpha, learning rate, and step count live in YAML so the same trainer can run a smoke config and a slightly longer demo config. `eval_steps` is optional: `0` skips mid-train evaluation (smoke), and the demo config evaluates every 40 steps. After training, kiln writes `train_summary.json` and `loss_history.json` in the adapter directory. `python -m kiln runs --config configs/demo.yaml` reprints that record.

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

Training labels mask the instruction prefix so the loss is computed on the response tokens. The dataset is original study-tutor text written for this repository. `inspect` runs tokenizer-free quality checks (duplicate ids and instructions, short or long answers, prompt-head mix) and writes `artifacts/data_quality.json`. The dataset card is [data/CARD.md](../data/CARD.md).

## Eval protocol

Evaluation is intentionally plain:

1. Compute validation loss and perplexity on the held-out split for the base model and for the LoRA adapter.
2. Run the current prompt suite with the same decoding settings on both models. The bundled defaults stay in `kiln.prompts`. Edits are saved to `artifacts/eval_suite.json`. `python -m kiln suite` lists or replaces that suite, and `--run` scores it on the loaded generator.
3. Score each completion with reference-free text metrics: distinct-1, distinct-2, repetition rate, and completion length. These use whitespace tokens and do not download extra models.
4. Generate a small held-out sample of validation instructions and score the completions against the gold answers with exact match, token F1, and LCS F1. `--val-generate` defaults to 8 so a CPU eval stays practical.
5. Write `artifacts/eval_report.md` with the losses, the suite averages, the overlap table, the prompts, and the side-by-side generations. A JSON sidecar is written to `artifacts/eval_metrics.json` for local inspection and is gitignored.

Default eval decoding is greedy (`temperature=0`) with `repetition_penalty=1.2`, and generation stops on a second `### Instruction:` or a blank line. Those settings cut obvious loops. They do not turn a short CPU LoRA run into a tutor.

A short CPU LoRA run on distilgpt2 will not produce fluent tutoring. The report is still useful: it shows whether the adapter moved the loss, whether generations changed, how repetitive the samples are, and whether the serving path can load both variants.

Numbers in the README must come from a real run.

## Focused task metrics

`python -m kiln task-score` scores `{id, output}` JSONL predictions for the `home-commands` task. Only the first non-empty line counts, for every system.

- `exact_match`: the line is well formed and all three fields are right. A 95% Wilson interval comes with it.
- `valid_format`: each field appears once with an allowed value.
- `field_accuracy` and `per_field`: share of correct fields, including partial answers.
- `per_template`: exact match for each phrasing.
- `paired_comparison` in `kiln.task_metrics` counts wins and losses between two systems and runs an exact McNemar test.

Missing predictions count as wrong. Unknown or duplicate ids are errors.

## Focused task recipe

`append_eos` adds the end-of-sequence token to each training answer, and `lr_scheduler` picks the learning-rate schedule. Both default to the earlier behavior. `python -m kiln task-bench` compares baselines with the original and improved recipes on the same base model and refuses configs that could train on the test split. Results: [results/home-commands.md](results/home-commands.md).

The workshop reads `GET /task` and `GET /task/results`. A local `artifacts/task_results.json` takes priority over the recorded run.

## Serving

FastAPI loads the tokenizer and either the base model or the base model plus adapter.

- `GET /health` reports process status and which variants are available.
- `GET /checkpoints` lists saved adapters under `checkpoints/`. `POST /checkpoints/load` switches the running generator to one listed adapter. A short note lives in `note.txt` beside the adapter. `GET /checkpoints/note` and `PUT /checkpoints/note` read and write it. `python -m kiln notes --adapter` does the same from the CLI. CLI `generate`, `evaluate`, `serve`, `batch`, and `runs` accept `--adapter` with an id or `checkpoints/` path.
- `GET /ready` returns 200 when a generator is loaded and 503 otherwise.
- `GET /metrics` returns in-process counters: request count, error count, generate and stream calls, last latency, and last request id.
- `GET /serve/log` returns the most recent generate requests, including streamed workshop firings, with `latency_ms` and whitespace `completion_tokens`.
- `GET /prompts` returns the current eval suite. `PUT /prompts` saves edits. `POST /prompts/reset` restores the bundled defaults. `POST /eval/run` generates the current suite on both chambers and writes `artifacts/eval_metrics.json` plus `artifacts/eval_suite_report.md`. The documented `artifacts/eval_report.md` stays the last full `evaluate` run.
- `GET /templates` lists prompt templates. `POST /templates/render` requires every template field and returns the rendered instruction.
- `GET /variables` returns saved prompt values. `PUT /variables` stores them in `artifacts/prompt_variables.json`. `POST /variables/fill` replaces `{named}` slots in a prompt and remembers the values. `python -m kiln variables` lists, saves, or fills the same file.
- `GET /search` searches saved templates and recent prompts. `POST /generate` records the prompt in `artifacts/recent_prompts.json`. `python -m kiln search` uses the same catalog.
- `GET /history` lists saved generations. `POST /history` stores a workshop firing with the prompt, view, chamber texts, and decode settings. `GET /history/{id}` reopens that record. `GET /history/compare` compares two saved firings and reports prompt, decode-setting, and output differences. `GET /history/{id}/export` downloads one saved generation as JSON, Markdown, or CSV, including the prompt, decode settings, and chamber outputs. CLI generate also writes a firing. `python -m kiln history` lists the file, `--id` prints one record, `--export --id` writes that record, and `--left`/`--right` compare two records.
- `GET /summary` returns the active adapter run summary: dataset quality, train settings from `train_summary.json` when present, the last eval snapshot, and live serve status. `python -m kiln summary` prints the same record from disk and marks serve as not serving.
- `GET /train/log` returns the latest training log for the active adapter, or the newest saved adapter under `checkpoints/`. It includes train and eval loss rows from `loss_history.json`. `python -m kiln log` prints the same record.
- `GET /dataset` returns the tokenizer-free inspect report for the bundled instruction file.
- `GET /dataset/preview` shows a few formatted training examples and the deterministic train and eval split before `prepare` or `train`. `python -m kiln preview` prints the same record.
- `GET /eval` returns a compact snapshot of the last local eval metrics, or 404 if evaluate has not been run.
- `GET /eval/cases` lists cases from that snapshot. Held-out rows keep the gold answer as expected text. Suite rows fill expected text from the instruction file when the prompt matches. `GET /eval/cases/{id}` opens one case with the prompt, expected text, and model output. `python -m kiln cases` lists the same records, and `--id` prints one case.
- `GET /eval/export` downloads the last eval snapshot as JSON, Markdown, or CSV. `python -m kiln export` writes the same formats from the local metrics file.
- `POST /generate/batch` generates up to 8 prompts and returns whitespace-token metrics for each completion.
- `POST /compare` scores the same prompts on both chambers. Lower repetition wins. A repetition tie goes to higher distinct-1.
- `GET /decode/presets` lists named decode presets stored in `artifacts/decode_presets.json`. `PUT /decode/presets` saves one preset. `DELETE /decode/presets` removes it. `python -m kiln presets` lists, saves, loads, or deletes the same file.
- `POST /tokenize` formats the prompt the same way generate does and returns the token list and token count. The stub workshop uses whitespace tokens. A loaded generator uses the model tokenizer. `python -m kiln tokenize --stub` prints the same record without downloading weights.
- `POST /generate` accepts a prompt, `max_tokens`, `min_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `no_repeat_ngram_size`, `seed`, `stop`, and a model variant (`base` or `adapter`). Streaming is supported when the client asks for it. Non-stream responses include `request_id`, `latency_ms`, whitespace `completion_tokens`, `stopped`, and `stop_hit`. Every generate response also sets `X-Request-Id`. Defaults keep n-gram blocking and the seed unset so earlier greedy eval reports stay comparable. `python -m kiln generate`, `evaluate`, and `batch` accept `--stop` and `--no-stop`.

The workshop UI sends the same prompt to both variants and shows the two completions side by side. Preview tokens shows the formatted prompt and token count before a firing. Named decode presets save the current decode controls and restore them later. Prompt chips fill the work order from the current eval suite. The suite editor can replace those prompts and then run eval. A template picker fills the work order from a named template after its fields are set. The workshop also detects `{named}` slots in the work order, fills them before generation, and reuses the saved values. Prompt search looks through those templates and recent prompts, then loads a match into the work order. `python -m kiln templates` lists the same catalog. A saved-adapter picker lists `python -m kiln checkpoints` and loads one adapter for later generate calls. The picker can save a short note on that adapter. An active-run panel reads `GET /summary` for that adapter. A training-log panel reads `GET /train/log` and lists the latest train and eval loss rows. `python -m kiln evaluate --adapter` scores that same saved adapter. Fire eval suite sends the chip prompts to `POST /generate/batch` and lists each prompt with base and adapter lengths. `python -m kiln batch` writes the same rows as JSONL. Decode controls include temperature, max tokens, top-p, repetition penalty, min tokens, no-repeat n-gram size, an optional seed, the default stop sequences, and a custom stop field. Copy buttons sit under each chamber. After a firing, the page shows the decode settings that were used and live distinct-1 / repetition scores for each completion. Panels above the form show dataset quality with train and eval examples from the current split, the last eval snapshot when one exists with Markdown, JSON, and CSV export links, serve metrics, and a short serve log of recent generate requests. A firing history lists recent generations. Clicking a row restores the prompt, decode settings, and stored chamber outputs without firing again. The same panel can export one saved firing with its prompt, decode settings, and chamber outputs, and can compare two saved firings side by side. The suite editor lists the current eval prompts, saves a replacement list, and runs eval. The last-eval panel lists those cases; opening one shows the prompt, expected text, and base and adapter output. FastAPI serves that UI at `/` and the JSON API at `/health`, `/ready`, `/metrics`, `/serve/log`, `/prompts`, `/prompts/reset`, `/templates`, `/templates/render`, `/variables`, `/variables/fill`, `/search`, `/history`, `/history/{id}/export`, `/history/compare`, `/checkpoints`, `/checkpoints/load`, `/checkpoints/note`, `/summary`, `/train/log`, `/dataset`, `/dataset/preview`, `/eval`, `/eval/cases`, `/eval/export`, `/eval/run`, `/decode/presets`, `/tokenize`, `/generate`, `/generate/batch`, and `/compare`.

## CPU constraints

Smoke tests use `sshleifer/tiny-gpt2`, a short sequence length, and a small batch size. The documented demo uses ungated `distilgpt2`. Training code must not assume CUDA.
