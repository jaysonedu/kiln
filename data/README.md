# Instruction data

`instructions.jsonl` is an original study-tutor set written for kiln. Each line is one JSON object:

```json
{"id": "kt-001", "instruction": "Explain what a hash map is.", "response": "A hash map stores key-value pairs."}
```

Run `python -m kiln prepare` to write `data/processed/train.jsonl`, `data/processed/val.jsonl`, and `artifacts/data_stats.json`.

Do not replace this file with scraped or copyrighted corpora.
