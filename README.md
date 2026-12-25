# What Does Knowledge Distillation Transfer?

Code, data and results for the paper

> **What Does Knowledge Distillation Transfer? Small Language Models for Information Extraction and Violence Detection on German Social-Media Comments**
> Janneck Röckelein and Marius Kiskemper, 2026

We distill GPT-4.1 into three small language models (Qwen 2.5 1.5B and 7B, Phi-4-Mini 3.8B). For each German comment, the models fill 15 fields in one JSON object, including whether the comment is violent. We compare two training methods, supervised fine-tuning (SFT) and orthogonal subspace fine-tuning (OSFT), and evaluate 40 systems on 500 comments.

> [!WARNING]
> The data comes from a corpus of right-wing extremist tweets. It contains hate speech, slurs, calls for violence and names of real people.

## Main results

| System | Violence detection, macro-F1 [95% CI] | Extraction, content (of 28) | Extraction, format (of 4) |
|---|---|---|---|
| GPT-4.1 teacher pipeline | 0.826 [0.761, 0.880] | 27.17 | 4.00 |
| **Qwen 2.5 7B SFT (3 epochs), best student** | **0.818 [0.749, 0.875]** | **24.96** | **3.95** |
| GPT-4.1 (detailed prompt) | 0.812 [0.747, 0.870] | 24.81 | 3.85 |
| GPT-4.1 (short prompt) | 0.752 [0.690, 0.808] | 23.64 | 3.03 |
| Qwen 2.5 7B base (detailed prompt) | 0.690 [0.610, 0.762] | 22.45 | 3.95 |

The best student has a higher macro-F1 than prompted GPT-4.1, but the difference is not significant. The content scores come from an LLM judge, the format scores from fixed rules. The content score of the teacher pipeline is probably too high, because GPT-4.1 judged its own annotations there. For all other systems, these annotations are the reference.

## What are you looking for?

| In the paper | Here |
|---|---|
| Tables 1, 2, 3, 5, 6 and 7 | [`results/`](results/), one file per table |
| Other evaluation numbers in the text | [`results/text_numbers.csv`](results/text_numbers.csv), each with its section |
| Table 4 (training settings) | [`pipeline/README.md`](pipeline/README.md#training-settings) |
| Figure 1 (the whole pipeline) | [`pipeline/`](pipeline/), steps 1 to 8 |
| Prompts (Appendix A) | [`pipeline/prompts/`](pipeline/prompts/) |
| Output fields (Appendix B) and file formats | [`data/README.md`](data/README.md) |
| Answers and judge scores of all 40 systems | [`data/outputs/`](data/outputs/), one file per system |
| Annotations of the 6,855 training comments | [`data/training_annotations.jsonl`](data/training_annotations.jsonl) |
| Residual errors (Section 4.3, Appendix D) | [`analysis/errors.py`](analysis/errors.py) |
| Robustness checks (Appendix E) | [`analysis/robustness.py`](analysis/robustness.py) |
| Near-duplicate check (Appendix E) | [`analysis/corpus_texts.py`](analysis/corpus_texts.py), results in [`results/corpus_checks.csv`](results/corpus_checks.csv) |

The prompts, comments and judge explanations are in German. Field names and code are in English.

## Reproduce the numbers

```bash
pip install -r requirements.txt
python reproduce.py
```

This recomputes every results table from the logged answers in less than a minute and compares it with `results/`. It needs no GPU and no API key. We tested it with Python 3.11 and 3.12. The files contain rounded values, and the paper rounds the full values. If you round the values in the files again, the last digit can differ.

## Add the comments

The comments themselves are not in this repository. They belong to the GermEval 2025 corpus and are available from its [official repository](https://github.com/Communication-Forensics-Lab/harmful-content-detection) in the folder `GermEval2025/data/vio/`. With them you can also run:

```bash
python reproduce.py --corpus vio_train.csv
python pipeline/1_draw_evaluation_set.py vio_trial.csv
```

The first command checks for near-duplicates, adds the comments to the answers, lists the error cases, and rebuilds the original training file and gold annotations. The second one draws the 500 evaluation comments again. Both write to `local/`, which git ignores. Please do not publish these files.

## What cannot be repeated exactly

The annotation, the training and the judging need GPT-4.1 or GPUs, so a new run can give other results. The repository therefore contains the logged answers and scores of all 40 systems. We do not release model weights, because fine-tuned models can repeat training comments word for word. [`pipeline/README.md`](pipeline/README.md) lists what is missing or was not logged.

## Names and quotes

The extracted fields contain names of people, and some answers quote comments in part or in full. We did not mask them, because this would destroy the extraction results. Please treat this data with care, and do not use it to identify or profile people. [`data/README.md`](data/README.md) has the details.

## License and citation

Copyright (C) 2026 Janneck Röckelein and Marius Kiskemper. Code and data are released under [GPL-3.0-only](LICENSE), to match the GPL-3.0 license of the corpus.

Please cite the paper and the corpus. [`CITATION.cff`](CITATION.cff) contains both entries.
