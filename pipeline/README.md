# Pipeline

The steps from the corpus to the scores, in order:

| Step | File | Needs | Writes |
|---|---|---|---|
| 1. Draw the 500 evaluation comments | `1_draw_evaluation_set.py` | `vio_trial.csv` | `evaluation_comments.csv` |
| 2. Annotate them with the teacher pipeline (gold annotations) | `2_annotate_evaluation_set.ipynb` | step 1, GPT-4.1 | `gold_annotations.json` |
| 3. Annotate the training split, filter, export for training | `3_generate_training_data.ipynb` | step 1, `vio_train.csv`, GPT-4.1 | `training_data.jsonl` |
| 4. Train with SFT | `4_train_sft.ipynb` | step 3, GPU cluster | checkpoints on the cluster |
| 5. Train with OSFT | `5_train_osft.ipynb` | step 3, GPU cluster | checkpoints on the cluster |
| 6. Ask each system for its 500 answers | `6_run_systems.py` | `vio_train.csv`, and GPT-4.1 or a server with the model (base model or checkpoint from step 4 or 5) | `runs/SYSTEM.json` |
| 7. Score the 39 systems against the gold annotations | `7_judge_systems.ipynb` | steps 1, 2 and 6, GPT-4.1 | `scores/SYSTEM.json` |
| 8. Score the gold annotations | `8_judge_teacher.ipynb` | steps 1 and 2, GPT-4.1 | `scores/gpt-4.1_teacher-pipeline.json` |

All prompts are in `prompts/`, in German.

## Before you start

- All steps read and write their files in `local/`, which git ignores. Put the official files `vio_train.csv` and `vio_trial.csv` into the main folder.
- Put your keys into a file `.env` in the main folder: `AZURE_API_BASE` and `AZURE_API_KEY` for an Azure OpenAI deployment named `gpt-4.1`, `OPENSHIFT_API_SERVER` and `OPENSHIFT_TOKEN` for the cluster. Script 6 needs the Azure values as environment variables.
- You can skip steps 2 and 3: `python reproduce.py --corpus vio_train.csv` writes our gold annotations and training file to `local/`.
- The scripts in `analysis/` read the published answers and scores in `data/outputs/`, not those of a new run.
- We cleaned up the notebooks for this release and have not run them with GPT-4.1 or on the cluster since.

## Annotation

- GPT-4.1 on Azure OpenAI, API version `2025-01-01-preview`, temperature 0.
- SDG Hub 0.7.4.dev1, commit `c4f72046ee6fd3abc153838440d150b3a6f91a31`.
- The four stages are entities, content, linguistic quality, and the violence decision. Stage 4 also sees the results of the first three.
- Filters for the training data: 7,783 comments, minus 168 where the request failed or gave no violence label, minus 296 where the teacher's violence label differs from the human label, minus 464 that are in the evaluation set (`vio_trial.csv` is part of `vio_train.csv`), gives 6,855.
- The Azure content filter blocked eight evaluation comments at stage 4. Script 1 replaces them with random comments of the same class.

## Training settings

These settings are the same for all runs (Table 4 in the paper):

| Setting | Value |
|---|---|
| Effective batch size | 64 (108 steps per epoch) |
| Learning rate | 5e-6, cosine schedule, 10 warm-up steps |
| Epochs | 3, with a checkpoint after each epoch |
| Sequence length limit | 4,096 tokens |
| Token limit per GPU | 16,384 |
| Seed | 42 |
| Loss | only on the assistant's JSON answer |
| Software | Training Hub and Kubeflow on OpenShift AI |

Notebooks 4 and 5 show the runs of Qwen 2.5 1.5B with SFT and OSFT-1. The other runs differ only in these values and in project and job names:

| Run | `base_model` | `unfreeze_rank_ratio` | `use_liger` | Notebook |
|---|---|---|---|---|
| Qwen 2.5 1.5B SFT | `Qwen/Qwen2.5-1.5B-Instruct` | – | not set | 4 |
| Qwen 2.5 1.5B OSFT-1 | `Qwen/Qwen2.5-1.5B-Instruct` | 0.25 | `True` | 5 |
| Qwen 2.5 1.5B OSFT-2 | `Qwen/Qwen2.5-1.5B-Instruct` | 0.5 | `True` | 5 |
| Phi-4-Mini SFT | `microsoft/Phi-4-mini-instruct` | – | not set | 4 |
| Phi-4-Mini OSFT-1 | `microsoft/Phi-4-mini-instruct` | 0.25 | `False` | 5 |
| Phi-4-Mini OSFT-2 | `microsoft/Phi-4-mini-instruct` | 0.5 | `False` | 5 |

These six runs used four L40S GPUs with 48 GB each and the image `quay.io/modh/training:py312-cuda128-torch280`. SFT ran on FSDP1 (full shard, parameters offloaded to the CPU) and OSFT on FSDP2. In the Qwen 2.5 1.5B runs, the sequence length limit removed one of the 6,855 training examples.

The three 7B runs (SFT, OSFT-1, OSFT-2) used `Qwen/Qwen2.5-7B-Instruct` with the same settings as Qwen 2.5 1.5B, on eight A100 GPUs with 80 GB each.

## Answers and scores

- Each system except the teacher pipeline got one request per comment, with temperature 0 and at most 1,024 new tokens. The trained models got the short prompt.
- NuExtract got its own prompt format with a JSON template. The ICL (in-context learning) variants also got five examples. Three of them are corpus comments, so `prompts/nuextract_examples.txt` contains their ids instead, and script 6 fills in the texts.
- Notebook 7 scores one system per run, set its name in `SYSTEM`. Each answer goes to five judge prompts, one per group of fields.
- The files in `data/outputs/` join the answers with their scores by comment id and leave out the comments. The totals (`total_points` in step 7, `total_score` in step 8) are called `score_total` there.

## What is missing

- **7B training:** the script and the log are not available, so the loss values in Table 4 of the paper cover only the two smaller models.
- **Model server:** we used vLLM, but did not log its version and settings.
- **Training Hub:** we did not log its version. For the two smaller models, it came with the training image named above.
