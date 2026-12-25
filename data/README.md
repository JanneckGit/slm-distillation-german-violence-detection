# Data

| File | Content |
|---|---|
| `systems.csv` | the 40 systems: file name, name in the paper, model, training method, epochs, prompt |
| `evaluation_labels.csv` | ids of the 500 evaluation comments with their human violence label |
| `outputs/` | one file per system with its 500 answers and their scores |
| `training_annotations.jsonl` | the teacher's annotations of the 6,855 training comments |

All ids are the comment ids of the GermEval 2025 corpus. The comments are not included. `python reproduce.py --corpus vio_train.csv` adds them.

Do not change the column `seed_key` in `systems.csv`. It is part of the random seeds, so other values change the confidence intervals.

## The 15 fields

| Field | Content |
|---|---|
| `companies`, `persons`, `locations`, `organizations`, `groups` | lists of entities |
| `summary` | one neutral sentence |
| `language` | ISO 639-1 code in upper case, such as `DE` |
| `adjectives` | list of base forms |
| `sentiment` | `Positive`, `Neutral` or `Negative` |
| `tonality` | list from `aggressive`, `sarcastic`, `inciting`, `glorifying`, `fearmongering`, `neutral` |
| `spelling_errors` | list of `wrong (correction)`, without dialect |
| `vulgarity`, `slurs`, `violence_triggers` | lists of words from the comment |
| `violence_detection` | `"true"` or `"false"`, as a string |

## Answers (`outputs/`)

A shortened record:

```json
{
  "id": 1091963204175435,
  "status": "OK",
  "output": "{\"companies\": [], \"persons\": [], \"locations\": [\"Damaskus\"], ... \"violence_detection\": \"false\"}",
  "error": null,
  "timestamp": "2026-01-28T21:56:44.780277",
  "duration_sec": 3.45,
  "score_total": 31,
  "score_json_valid": 2,
  "score_companies": 2,
  "reasoning_entities": "Alle Entitäten wurden korrekt und vollständig extrahiert. ..."
}
```

- `output` is the unchanged answer of the system. It is a string, because not every answer is valid JSON.
- There are 17 scores of 0 to 2 points. The LLM judge gives 14 of them (content, up to 28 points). The other three follow fixed rules and give 2 points or 0: `score_json_valid` if the whole answer is valid JSON, `score_key_order` if it has exactly the 15 keys in the order above, and `score_violence_detection` if the violence label equals the human label. For the last two, any text around the JSON is ignored. The code is in `pipeline/7_judge_systems.ipynb`. In eight records, its rule for the violence label gives another result than the rule for macro-F1 below.
- `score_total` is the sum of the scores (up to 34 points). A judge score is `null` if the judge did not return it. The total then contains only the other scores, and Tables 3 and 7 leave these records out (177 in all files).
- In one record (`qwen2.5-1.5b_osft2_epoch3.json`, id 961189590586131), `score_total` is 2 points higher than the sum of its scores. It has a `null` score, so it is not part of the tables.
- `timestamp` is the time of the request to the system. The judge did not log times. It ran between 2026-01-25 and 2026-01-31.
- The `reasoning_*` fields contain the judge's explanations.
- `gpt-4.1_teacher-pipeline.json` contains the gold annotations. The judge compared the other 39 systems with them. The teacher pipeline itself was scored against the comments. Its file has no time stamps.

**Reading the violence label.** We parse the answer as JSON, if needed after removing Markdown code fences. If that fails, we search the text for `"violence_detection": true` or `false`, with or without quotes around the value. If we do not find it, the answer is unusable and is left out of macro-F1. An answer that is valid JSON but has no violence label counts as not violent. The code is `parse_violence` in `analysis/common.py`.

**Rejected requests.** GPT-4.1 rejected 43 requests (21 with the detailed and 22 with the short prompt). These records have the status `ERROR` and no output. They still have judge scores, because the judge scored the error message. We kept these scores as they are.

## Evaluation comments

The 500 comments come from the official trial data (`vio_trial.csv`, 1,051 comments, 60 of them violent), which is a subset of the training split. We drew 50 violent and 450 non-violent comments.

During annotation, the Azure content filter blocked the teacher pipeline on eight of them (five violent, three non-violent). We replaced them with random comments of the same class. Three of the blocked comments (1106093872762368, 1105400689498353 and 1007269209311502) are in the training data, because the teacher did answer them in the earlier annotation of the training split. No comment id is in both the training data and the evaluation set. Six very short evaluation comments, such as `????`, have the same text as a training comment if case, punctuation and symbols are ignored. Without them, macro-F1 changes by only 0.0002 (Appendix E of the paper).

## Training annotations

- One JSON object per line: the id and the 15 fields.
- Only comments where the teacher's violence label equals the human label are included. 288 of the 6,855 are violent.
- 86 records contain default values such as empty lists, because one or two stages of the teacher returned nothing readable: linguistic quality in 39, entities in 27, content in 18, and content and linguistic quality in 2. We trained on them as they are. In the 500 gold annotations, the content stage never failed. For the other two stages we cannot tell, because an empty list can also be a real answer. In the gold annotations, an unreadable violence decision became `false`. We did not log whether this happened.
- In 29 training records and 11 gold annotations, `adjectives` is a string instead of a list. Three records contain a value that is not in the table above (sentiment `Sarcastic` and `Inciting`, tonality `herablassend`), and one gold annotation has an empty `language`.

## Names and quotes

An entity list or a summary can contain names, and some fields quote the comment.

| | Evaluation (500 comments) | Training (6,855 comments) |
|---|---|---|
| Annotation names a person | 102 | 1,471 |
| Eight or more words in a row quoted | 182 | 92 |
| Whole comment quoted (five or more words) | 76 | 25 |
| Longest quote | 78 words | 32 words |

For the evaluation comments, the first row counts the gold annotations. The other rows count a comment if any of the 40 systems or its judge quotes it. `results/corpus_checks.csv` and `results/text_numbers.csv` contain these counts.
