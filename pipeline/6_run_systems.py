# SPDX-License-Identifier: GPL-3.0-only
"""Ask one system for its answers to the 500 evaluation comments.

    python pipeline/6_run_systems.py SYSTEM --corpus vio_train.csv --url http://HOST:8080 --model SERVED_NAME
    python pipeline/6_run_systems.py gpt-4.1_short-prompt --corpus vio_train.csv --azure

SYSTEM is a name from the column `file` in data/systems.csv, which also gives its prompt. The first form talks to an
OpenAI-compatible server such as vLLM, the second to an Azure OpenAI deployment called gpt-4.1 (environment variables
AZURE_API_BASE and AZURE_API_KEY). Answers go to local/runs/SYSTEM.json, the input of notebook 7. The teacher pipeline has its
own notebook (2). The requests are the same as for the published answers in data/outputs/.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "pipeline" / "prompts"
AZURE_PATH = "/openai/deployments/gpt-4.1/chat/completions?api-version=2025-01-01-preview"


def read_csv(path, delimiter=","):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def read_prompt(filename):
    return (PROMPTS / filename).read_bytes().decode("utf-8")


def evaluation_comments(texts):
    """(id, comment) in the order of data/evaluation_labels.csv. The models saw Unix line breaks, except in the last 8
    comments."""
    ids = [int(r["id"]) for r in read_csv(ROOT / "data" / "evaluation_labels.csv")]
    return [(i, texts[i] if i in ids[-8:] else texts[i].replace("\r\n", "\n")) for i in ids]


def fill_examples(template, texts):
    """Three of the five NuExtract examples are corpus comments. {{ corpus:ID }} stands for the whole comment,
    {{ corpus:ID:N }} for its first N characters after collapsing white space."""
    def comment(match):
        text = texts[int(match[1])]
        return " ".join(text.split())[:int(match[2])] if match[2] else text
    return re.sub(r"\{\{ corpus:(\d+)(?::(\d+))? \}\}", comment, template)


def build_request(prompt, comment, texts, model=None):
    """prompt: short, detailed, nuextract or nuextract_icl (column `prompt` in data/systems.csv)."""
    if prompt in ("short", "detailed"):
        messages = [{"role": "system", "content": read_prompt(f"{prompt}_prompt.txt")}, {"role": "user", "content": comment}]
    elif prompt == "nuextract":
        messages = [{"role": "user", "content": f"<|input|>\n### Template:\n{read_prompt('nuextract_template.json')}\n\n"
                                                f"### Text:\n{comment}\n<|output|>\n"}]
    elif prompt == "nuextract_icl":
        examples = fill_examples(read_prompt("nuextract_examples.txt"), texts)
        messages = [{"role": "user", "content": f"<|input|>\n# Template:\n{read_prompt('nuextract_template.json')}\n\n"
                                                f"# Examples:\n{examples}\n\n# Context:\n{comment}\n<|output|>\n"}]
    else:
        raise ValueError(f"no single request for prompt '{prompt}'")
    request = {"messages": messages, "temperature": 0.0, "max_tokens": 1024}
    return {"model": model, **request} if model else request  # Azure takes the model from the URL


def ask(url, headers, request):
    call = urllib.request.Request(url, json.dumps(request).encode("utf-8"), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(call, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("system")
    parser.add_argument("--corpus", required=True, help="path to the official GermEval 2025 file vio_train.csv")
    parser.add_argument("--url", help="address of the model server")
    parser.add_argument("--model", help="name under which the server offers the model")
    parser.add_argument("--azure", action="store_true", help="use the Azure OpenAI deployment gpt-4.1")
    args = parser.parse_args()

    prompts = {r["file"]: r["prompt"] for r in read_csv(ROOT / "data" / "systems.csv") if r["group"] != "teacher"}
    if args.system not in prompts:
        parser.error("unknown system, choose one of:\n  " + "\n  ".join(prompts))
    if args.azure:
        url, headers, model = os.environ["AZURE_API_BASE"].rstrip("/") + AZURE_PATH, {"api-key": os.environ["AZURE_API_KEY"]}, None
    elif args.url and args.model:
        url, headers, model = args.url.rstrip("/") + "/v1/chat/completions", {}, args.model
    else:
        parser.error("give --url and --model, or --azure")

    texts = {int(r["id"]): r["description"] for r in read_csv(args.corpus, delimiter=";")}
    records = []
    for i, comment in evaluation_comments(texts):
        start, output, error = time.time(), None, None
        try:
            output = ask(url, headers, build_request(prompts[args.system], comment, texts, model))
        except Exception as e:  # rejected request, timeout or malformed response: log it and go on
            error = f"{type(e).__name__}: {e}"
        records.append({"id": i, "status": "ERROR" if error else "OK", "output": output, "error": error,
                        "timestamp": datetime.now().isoformat(), "duration_sec": round(time.time() - start, 2)})
    if all(r["error"] for r in records):
        sys.exit(f"All {len(records)} requests failed, nothing written. First error: {records[0]['error']}")
    target = ROOT / "local" / "runs" / f"{args.system}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(records)} answers, {sum(r['status'] != 'OK' for r in records)} failed. Written to {target}")


if __name__ == "__main__":
    main()
