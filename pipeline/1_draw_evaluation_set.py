# SPDX-License-Identifier: GPL-3.0-only
"""Draw the 500 evaluation comments from the official GermEval 2025 file vio_trial.csv.

    python pipeline/1_draw_evaluation_set.py vio_trial.csv

50 violent and 450 non-violent comments are drawn with seed 42. During annotation, the Azure content filter blocked the
teacher pipeline on 8 of them (5 violent, 3 non-violent). They are replaced here by random comments of the same class.
The result is checked against data/evaluation_labels.csv and written with the comment texts to
local/evaluation_comments.csv, the input file of notebooks 2, 3, 7 and 8.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLOCKED = {1106093872762368, 1055117997859956, 1095902937114795, 1056654487706307,
           1105400689498353, 982694108435679, 1007269209311502, 862436197128138}


def violent(row):
    return row["VIO"].strip().lower() == "true"


def sample(rows, n):
    """n random rows without replacement, the same draw as DataFrame.sample(n, random_state=42) in pandas."""
    return [rows[i] for i in np.random.RandomState(42).choice(len(rows), size=n, replace=False)]


def draw(rows):
    first = sample([r for r in rows if violent(r)], 50) + sample([r for r in rows if not violent(r)], 450)
    first = sample(first, len(first))  # shuffle
    kept = [r for r in first if int(r["id"]) not in BLOCKED]
    used = BLOCKED | {int(r["id"]) for r in kept}
    pool = [r for r in rows if int(r["id"]) not in used]
    return kept + sample([r for r in pool if violent(r)], 5) + sample([r for r in pool if not violent(r)], 3)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python pipeline/1_draw_evaluation_set.py vio_trial.csv")
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        chosen = draw(list(csv.DictReader(f, delimiter=";")))
    with open(ROOT / "data" / "evaluation_labels.csv", encoding="utf-8", newline="") as f:
        published = [(r["id"], r["violent"]) for r in csv.DictReader(f)]
    if [(r["id"], str(violent(r)).lower()) for r in chosen] != published:
        sys.exit("The draw differs from data/evaluation_labels.csv. Is this the official vio_trial.csv?")

    for row in chosen[:-8]:  # the models saw Unix line breaks, except in the 8 replacements
        row["description"] = row["description"].replace("\r\n", "\n")

    target = ROOT / "local" / "evaluation_comments.csv"
    target.parent.mkdir(exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(chosen[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(chosen)
    print(f"{len(chosen)} comments, same ids, labels and order as data/evaluation_labels.csv. Written to {target}")


if __name__ == "__main__":
    main()
