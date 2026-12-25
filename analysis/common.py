# SPDX-License-Identifier: GPL-3.0-only
"""Shared loading and statistics, used by every script in this folder.

Three rules keep the published confidence intervals reproducible:
  1. Every bootstrap is seeded with 42 plus a checksum of the system's `seed_key` in data/systems.csv.
     Changing a seed_key changes the intervals; the display names can change freely.
     Only the split-half check in robustness.py has its own fixed seeds.
  2. Comments stay in the order of data/evaluation_labels.csv (the output files have the same order).
     Paired violence tests on the shared answers are the one exception: they sort the shared ids as text.
  3. Systems stay in the order of data/systems.csv, which decides ties.
"""
import csv
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOCAL = ROOT / "local"  # files with comment texts, ignored by git

SEED = 42
B = 10_000

TEACHER = "gpt-4.1_teacher-pipeline"
GPT_DETAILED = "gpt-4.1_detailed-prompt"
GPT_SHORT = "gpt-4.1_short-prompt"
STUDENT = "qwen2.5-7b_sft_epoch3"  # best student in the paper
OSFT_7B = "qwen2.5-7b_osft2_epoch2"
BASE_7B = "qwen2.5-7b_base_detailed-prompt"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_violence(output):
    """True / False, or None if the answer is unusable (no JSON and no violence label found)."""
    if output is None:
        return None
    for text in (output, re.sub(r"```json\s*|```", "", output)):
        try:
            return str(json.loads(text).get("violence_detection")).lower() == "true"
        except (ValueError, AttributeError):
            pass
    match = re.search(r'"violence_detection"\s*:\s*"?\s*(true|false)\s*"?', output, re.IGNORECASE)
    return match.group(1).lower() == "true" if match else None


SYSTEMS = {row["file"]: row for row in read_csv(DATA / "systems.csv")}
TRAINED = [s for s, row in SYSTEMS.items() if row["group"] == "trained"]
LABELS = {int(row["id"]): row["violent"] == "true" for row in read_csv(DATA / "evaluation_labels.csv")}
IDS = list(LABELS)
Y = np.array(list(LABELS.values()))
TRAINING = [json.loads(line) for line in (DATA / "training_annotations.jsonl").read_text(encoding="utf-8").splitlines()]
RECORDS = {s: json.loads((DATA / "outputs" / f"{s}.json").read_text(encoding="utf-8")) for s in SYSTEMS}

assert len(SYSTEMS) == 40 and len(TRAINED) == 27 and len(IDS) == 500
assert all([r["id"] for r in records] == IDS for records in RECORDS.values()), "ids or their order differ"

# Violence decision per system, aligned with IDS: 1 violent, 0 not violent, -1 unusable answer.
CODES = {s: np.array([{True: 1, False: 0, None: -1}[parse_violence(r["output"])] for r in records])
         for s, records in RECORDS.items()}


def name(system):
    return SYSTEMS[system]["name"]


def rng_for(*systems, suffix=""):
    key = "||".join(SYSTEMS[s]["seed_key"] for s in systems) + suffix
    return np.random.default_rng([SEED, zlib.crc32(key.encode("utf-8"))])


def counts(y, pred):
    """TP, FP, FN, TN along the last axis."""
    return tuple((a & b).sum(axis=-1).astype(float) for a, b in ((y, pred), (~y, pred), (y, ~pred), (~y, ~pred)))


def f1(y, pred):
    """(positive-class F1, macro-F1) along the last axis."""
    tp, fp, fn, tn = counts(y, pred)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(b), where=b > 0)

    pos, neg = ratio(2 * tp, np.asarray(2 * tp + fp + fn)), ratio(2 * tn, np.asarray(2 * tn + fn + fp))
    return pos, (pos + neg) / 2


def macro_f1(y, pred):
    return f1(y, pred)[1]


def ci95(draws):
    return tuple(float(q) for q in np.percentile(draws, (2.5, 97.5)))


def p_two_sided(draws):
    return min(1.0, 2 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))


def mcnemar(b, c):
    """Exact two-sided McNemar test."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def paired_test(first, second, strict=False):
    """Paired bootstrap on macro-F1 and McNemar. strict: unusable answers count as 'not violent'."""
    a, b = CODES[first], CODES[second]
    if strict:
        index = np.arange(len(IDS))
    else:
        index = np.array(sorted(np.flatnonzero((a >= 0) & (b >= 0)), key=lambda i: str(IDS[i])))
    y, a, b = Y[index], a[index] == 1, b[index] == 1
    draw = rng_for(first, second, suffix="||strict" if strict else "").integers(0, len(y), size=(B, len(y)))
    diff = macro_f1(y[draw], a[draw]) - macro_f1(y[draw], b[draw])
    only_first, only_second = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    return {"n": len(y), "delta": float(macro_f1(y, a) - macro_f1(y, b)), "ci": ci95(diff), "p": p_two_sided(diff),
            "se": float(diff.std(ddof=1)), "b": only_first, "c": only_second, "p_mcnemar": mcnemar(only_first, only_second)}


class Numbers:
    """Collects the numbers of the running text for results/text_numbers.csv."""

    def __init__(self):
        self.rows = []

    def add(self, section, quantity, value, ci=None, p=None, n=None):
        fmt = lambda x: "" if x is None else (x if isinstance(x, str) else f"{x:.4f}" if isinstance(x, float) else str(x))
        low, high = ci if ci else (None, None)
        self.rows.append({"section": section, "quantity": quantity, "value": fmt(value), "ci_low": fmt(low),
                          "ci_high": fmt(high), "p": fmt(p), "n": fmt(n)})


def show(run, *args):
    """Run one analysis on its own and print its tables and text numbers."""
    numbers = Numbers()
    tables = run(numbers, *args)
    for title, rows in {**tables, "text numbers": numbers.rows}.items():
        print(f"\n{title}")
        print("\n".join("  " + " | ".join(str(v) for v in row) for row in [list(rows[0]), *(r.values() for r in rows)]))
