# Dataset card: kiln study-tutor instructions

## Summary

`instructions.jsonl` is an original 160-example instruction set written for kiln. Each row is a short computer-science or ML-engineering question plus a concise tutor-style answer. The file is meant to be read in full by a reviewer and to stay small enough for a CPU LoRA demo.

## Fields

| Field | Type | Notes |
| --- | --- | --- |
| `id` | string | Stable `kt-001` … `kt-160` |
| `instruction` | string | One question or request |
| `response` | string | Short original answer |

Training formats a row as:

```text
### Instruction:
{instruction}

### Response:
{response}
```

Labels mask the instruction prefix so the loss is computed on the response tokens.

## Provenance

- Written for this repository. Not scraped, not copied from textbooks, and not a public instruction dump.
- Voice: concise study tutor.
- License: MIT, same as the rest of kiln.

## Size and mix

Run `python -m kiln inspect` to reprint tokenizer-free counts. On the bundled file those checks currently report:

- 160 unique ids, instructions, and responses
- Instruction length 2–10 words (median 5)
- Response length 19–40 words (median 27)
- Prompt openers: What, Explain, Why, Give, Describe

`prepare` still writes the token-length stats used by training.

## Intended use

- Smoke and demo LoRA fine-tuning on CPU
- Base vs adapter evaluation
- Workshop prompts that stay in the same study-tutor domain

## Limitations

- The set is tiny. It is a pipeline fixture, not a general tutoring corpus.
- Answers are short on purpose so a 128-token demo window rarely truncates.
- There is no multilingual coverage, no code-execution traces, and no human preference labels.
- A short CPU LoRA run on this file will not produce a reliable tutor.

## Quality checks

`inspect` flags duplicate ids, duplicate instructions (case-insensitive), responses shorter than 12 words, responses longer than 80 words, and instructions longer than 24 words. The bundled file currently passes those checks. The JSON sidecar is written to `artifacts/data_quality.json` and stays gitignored.
