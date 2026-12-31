# Contributing

Thanks for looking at kiln. This is a portfolio project; small, focused changes are welcome.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

On bash, activate with `source .venv/bin/activate`.

## Checks

```powershell
python -m pytest
```

Keep unit tests independent of network access when you can. If a test needs `sshleifer/tiny-gpt2`, mark it so CI can skip or cache the download.

## Pull requests

1. Branch from `main`.
2. Keep commits small and use conventional prefixes (`feat:`, `docs:`, `test:`, `ci:`, `fix:`).
3. Do not commit checkpoints, virtualenvs, Hugging Face caches, or secrets.
4. Describe what changed and how you verified it.

## Dataset

Examples under `data/` must stay original. Do not paste copyrighted corpora, scraped forum dumps, or licensed textbook passages.

## Code style

- Python 3.12, typed public functions where it helps.
- Config lives in YAML under `configs/`.
- CLI entry point is `python -m kiln`.
