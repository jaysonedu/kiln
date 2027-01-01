# home-commands benchmark

Measured on CPU (4 cores) with `distilgpt2` on the 120-command test split of [home-commands](../../data/tasks/home-commands/CARD.md). No test phrasing or target combination appears in training. Every output is in [home-commands.json](home-commands.json).

| System | Exact match | 95% interval | Valid format | Field accuracy |
| --- | ---: | ---: | ---: | ---: |
| Copy nearest training answer (no model) | 0.0% | 0.0–3.1% | 100% | 65.6% |
| Base model, zero-shot | 0.0% | 0.0–3.1% | 0.0% | 0.0% |
| Base model, 8 retrieved examples | 25.8% | 18.8–34.3% | 98.3% | 68.6% |
| LoRA, original recipe | 0.0% | 0.0–3.1% | 0.0% | 57.2% |
| LoRA, original recipe + end token | 11.7% | 7.1–18.6% | 15.0% | 55.0% |
| LoRA, improved recipe | 100% | 96.9–100% | 100% | 100% |

Exact match across training seeds 17, 18, and 19: original 0%, 0%, 0%; original + end token 11.7%, 8.3%, 11.7%; improved 100%, 100%, 100%.

Against the few-shot baseline the improved recipe wins 89 commands, loses 0, and ties 31 (exact McNemar p = 3.2e-27).

## Example

`test-003`: "Let the heater run at 50 percent in the living room." Expected `device=heater; room=lounge; level=50`.

| System | Output |
| --- | --- |
| Base, zero-shot | The heater is not working. |
| Base, 8 examples | `device=speaker; room=lounge; level=45` |
| Original recipe | `device=heater; room=heater; level=50; level=50; level=50; level=` |
| Original + end token | `device=heater; room=living room; level=50` |
| Improved recipe | `device=heater; room=lounge; level=50` |

## What changed

| Setting | Original (`task-baseline.yaml`) | Improved (`task-recipe.yaml`) |
| --- | --- | --- |
| LoRA rank / alpha | 8 / 16 | 16 / 32 |
| Target modules | `c_attn` | `c_attn`, `c_proj`, `c_fc` |
| Learning rate | 0.0002, linear | 0.001, cosine |
| Warmup steps | 8 | 16 |
| Weight decay | 0.01 | 0 |
| End-of-answer token | no | yes |
| Batch × accumulation | 2 × 2 | 4 × 1 |

Both run 160 steps, see 640 examples, and train in about 30 seconds. The original recipe copies the settings of `configs/demo.yaml`.

## Protocol

- All systems use greedy decoding, at most 24 new tokens, and no repetition penalty. Only the first non-empty line is scored.
- The few-shot baseline puts the 8 training commands with the highest word overlap in front of each test command. Eight beat 2 and 4 on dev (23.3% vs 1.7% and 20.0%).
- The improved recipe was the first one tried. It reached 100% on dev, so nothing else was tuned. The recipe and shot count were fixed before any test scoring.

## Caveats

- The task is synthetic and easy. A hand-written parser that knows the synonym table would also solve it. A perfect score here says the pipeline learns a narrow format, and says nothing about open-ended chat.
- Test commands come from only five phrasings, so they are not independent. The intervals and p-values overstate certainty.
- Copying a training answer can never be exactly right, because targets do not cross splits. Only its field accuracy is informative.
- Zero-shot `distilgpt2` has no way to know the output format. The few-shot row is the fair untrained baseline.
- The original recipe never learns to stop. Adding only the end token raises exact match to about 10%. The other settings changed together, so this run does not isolate which of them mattered.

## Reproduce

```bash
python -m kiln task-bench --train
python -m kiln task-bench --train --seed 18 --output artifacts/task_results_s18.json
```

One run takes about two minutes on 4 CPU cores and writes `artifacts/task_results.json`.
