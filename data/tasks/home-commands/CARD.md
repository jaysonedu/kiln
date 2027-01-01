# home-commands

A narrow parsing task with one correct answer per input. The model reads a short home-device command and writes three fields.

```text
Set the blinds in the office to 60 percent.
device=blinds; room=office; level=60
```

| Field | Values |
| --- | --- |
| device | light, fan, speaker, heater, blinds |
| room | kitchen, bedroom, office, garage, lounge, hallway |
| level | 5 to 95 in steps of 5 |

Some values appear under another name in the command, such as "lamp" for light or "living room" for lounge.

## Splits

| Split | Examples | Phrasings | Use |
| --- | ---: | ---: | --- |
| train | 480 | 14 | Fine-tuning and few-shot examples |
| dev | 60 | 3 | Choosing the training recipe |
| test | 120 | 5 | Final measurement |

`src/kiln/task_data.py` generates every row from seed 17. `python -m kiln task --build` rewrites the files, and `python -m kiln task` reports the leakage check.

Each phrasing template and each (device, room, level) target belongs to exactly one split. The check also confirms that no id or normalized command crosses splits. Individual field values and their alternate names appear in every split on purpose, so the test measures new phrasings of new combinations.

## Limitations

The commands are synthetic and cover one domain in English. Five test phrasings give a narrow view of how the model handles wording people actually use.
