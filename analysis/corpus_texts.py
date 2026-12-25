# SPDX-License-Identifier: GPL-3.0-only
"""Everything that needs the comment texts, which are not part of this repository.

    python analysis/corpus_texts.py vio_train.csv    prints the near-duplicate check (Appendix E) and the text overlap

vio_train.csv is the official GermEval 2025 file. reproduce.py --corpus also uses this script to write the outputs with
their comments, the gold annotations and the training file. Those files go to local/, which git ignores.
Please do not publish them.
"""
import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import CODES, IDS, LABELS, LOCAL, RECORDS, ROOT, STUDENT, TEACHER, TRAINING, Y, macro_f1, name, show

CORPUS_SHA1 = "f7a8ec663fcd6d5211c8a10d1cc4c511e66e4936"  # the official vio_train.csv


def load(path):
    """Comment texts of the official corpus file by id, unchanged."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    labels = {int(r["id"]): r["VIO"].strip().lower() == "true" for r in rows}
    if len(labels) != 7783 or any(labels.get(i) != violent for i, violent in LABELS.items()):
        sys.exit(f"{path} is not the training file used in the paper (7,783 comments with labels)")
    if hashlib.sha1(Path(path).read_bytes()).hexdigest() != CORPUS_SHA1:
        print(f"Warning: {path} is not identical to the official vio_train.csv. The files in local/ can differ from ours.")
    return {int(r["id"]): r["description"] for r in rows}


def near_duplicates(texts, numbers):
    """Evaluation comments whose text also occurs elsewhere in the corpus, and macro-F1 without them."""
    def normalize(text):
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()

    others = collections.Counter(normalize(t) for i, t in texts.items() if i not in LABELS)
    twins = [i for i in IDS if others[normalize(texts[i])]]
    numbers.add("App. E", "other comments in the corpus", sum(others.values()))
    numbers.add("App. E", "evaluation comments with a twin", len(twins), n=len(IDS))
    numbers.add("App. E", "of these, labeled violent", sum(LABELS[i] for i in twins))
    numbers.add("App. E", "ids of these comments", " ".join(map(str, twins)))
    keep = np.array([i not in twins for i in IDS])
    for s in (STUDENT, TEACHER):
        for label, mask in (("all comments", CODES[s] >= 0), ("without twins", (CODES[s] >= 0) & keep)):
            numbers.add("App. E", f"macro-F1, {name(s)}, {label}", float(macro_f1(Y[mask], CODES[s][mask] == 1)), n=int(mask.sum()))


def longest_run(a, b):
    """Length of the longest run of consecutive words that occurs in both word lists."""
    positions, best, previous = collections.defaultdict(list), 0, {}
    for k, word in enumerate(b):
        positions[word].append(k)
    for word in a:
        current = {k: previous.get(k - 1, 0) + 1 for k in positions.get(word, ())}
        best, previous = max([best, *current.values()]), current
    return best


def strings(value):
    """All strings in a parsed JSON value."""
    if isinstance(value, str):
        return [value]
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [s for child in children for s in strings(child)]


def text_overlap(texts, numbers):
    """How much of the comments the released files quote. Counted per comment: the longest run of consecutive words, ignoring
    case and punctuation, that the comment shares with one field of an answer or annotation or with one judge explanation."""
    def words(text):
        return re.findall(r"\w+", text.lower())

    def evaluation_fields():
        for records in RECORDS.values():
            for r in records:
                try:
                    fields = strings(json.loads(r["output"] or ""))
                except ValueError:
                    fields = [r["output"] or ""]
                yield r["id"], fields + [v for k, v in r.items() if k.startswith("reasoning_") and v]

    training_fields = ((a["id"], strings({k: v for k, v in a.items() if k != "id"})) for a in TRAINING)
    for label, source in (("evaluation records", evaluation_fields()), ("training annotations", training_fields)):
        longest = collections.defaultdict(int)
        for i, fields in source:
            comment = words(texts[i])
            longest[i] = max([longest[i], *(longest_run(comment, words(field)) for field in fields)])
        whole = [i for i, run in longest.items() if run >= 5 and run == len(words(texts[i]))]
        numbers.add("data/README", f"{label}: comments quoted with 8 or more words in a row", sum(run >= 8 for run in longest.values()), n=len(longest))
        numbers.add("data/README", f"{label}: comments of 5 or more words quoted in full", len(whole), n=len(longest))
        numbers.add("data/README", f"{label}: longest quote in words", max(longest.values()))


def run(numbers, texts):
    near_duplicates(texts, numbers)
    text_overlap(texts, numbers)
    return {}


def write_new(path, text):
    """Write a file, but keep an existing one, because notebooks 2 and 3 of the pipeline write the same files."""
    if path.exists():
        print(f"{path}: already there, not replaced")
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


def write_local(texts):
    """Outputs with their comments, the gold annotations and the training file, for local use only."""
    folder = LOCAL / "outputs_with_comments"
    folder.mkdir(parents=True, exist_ok=True)
    for s, records in RECORDS.items():
        joined = [{"id": r["id"], "comment": texts[r["id"]], **r} for r in records]
        (folder / f"{s}.json").write_text(json.dumps(joined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # The models saw Unix line breaks, except in the last 8 comments.
    comments = {i: texts[i] if i in IDS[-8:] else texts[i].replace("\r\n", "\n") for i in IDS}
    gold = [{"comment_id": r["id"], "text": comments[r["id"]], **json.loads(r["output"])} for r in RECORDS[TEACHER]]
    write_new(LOCAL / "gold_annotations.json", json.dumps(gold, ensure_ascii=False, indent=2) + "\n")

    system_prompt = (ROOT / "pipeline" / "prompts" / "short_prompt.txt").read_text(encoding="utf-8")
    lines = []
    for annotation in TRAINING:
        comment = texts[annotation["id"]]  # must stay unchanged, including Windows line breaks
        target = {k: v for k, v in annotation.items() if k != "id"}
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": comment},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]
        lines.append(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    write_new(LOCAL / "training_data.jsonl", "".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python analysis/corpus_texts.py vio_train.csv")
    show(run, load(sys.argv[1]))
