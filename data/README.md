# Instruction data

`instructions.jsonl` is an original study-tutor set written for kiln. Each line is one JSON object:

```json
{"id": "kt-001", "instruction": "Explain what a hash map is.", "response": "A hash map stores key-value pairs."}
```

See [CARD.md](CARD.md) for provenance, size, intended use, and limitations.

Run `python -m kiln inspect` to check duplicates, length, and prompt mix without downloading a tokenizer. Run `python -m kiln prepare` to write `data/processed/train.jsonl`, `data/processed/val.jsonl`, and `artifacts/data_stats.json`.

Do not replace this file with scraped or copyrighted corpora.

## Focused task

`tasks/home-commands/` holds a separate command-parsing task with fixed train, dev, and test splits. See [its card](tasks/home-commands/CARD.md).
