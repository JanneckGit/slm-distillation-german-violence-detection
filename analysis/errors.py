# SPDX-License-Identifier: GPL-3.0-only
"""Residual errors: the counts of Section 4.3 and Appendix D.

    python analysis/errors.py                  the counts
    python analysis/errors.py vio_train.csv    also the case lists with the comments, written to local/
"""
import sys

import numpy as np

from common import CODES, IDS, LOCAL, RECORDS, STUDENT, SYSTEMS, TEACHER, TRAINED, Y, show, write_csv

ZERO_FIELDS = {"adjectives": "linguistics", "spelling_errors": "linguistics", "sentiment": "sentiment_tonality",
               "tonality": "sentiment_tonality", "summary": "summary"}  # field -> judge reasoning


def run(numbers, texts=None):
    student, teacher = CODES[STUDENT], CODES[TEACHER]
    wrong = {s: (code >= 0) & ((code == 1) != Y) for s, code in CODES.items()}
    right = {s: (code >= 0) & ((code == 1) == Y) for s, code in CODES.items()}

    def missed_by_all(systems, min_answers):
        answered = sum((CODES[s] >= 0).astype(int) for s in systems)
        return (answered >= min_answers) & (sum(wrong[s].astype(int) for s in systems) == answered)

    sets = {
        "student false negative": wrong[STUDENT] & Y,
        "student false positive": wrong[STUDENT] & ~Y,
        "only the student is right": right[STUDENT] & wrong[TEACHER],
        "only the teacher pipeline is right": wrong[STUDENT] & right[TEACHER],
        "missed by all trained variants that answered (at least 20)": missed_by_all(TRAINED, 20),
        "missed by all systems that answered (at least 35)": missed_by_all(SYSTEMS, 35),
    }
    for label, mask in sets.items():
        numbers.add("4.3, App. D", label, int(mask.sum()))
    tp = int((right[STUDENT] & Y).sum())
    numbers.add("4.3", "student recall on violent comments", tp / (tp + int(sets["student false negative"].sum())))
    numbers.add("4.3", "student precision on violent comments", tp / (tp + int(sets["student false positive"].sum())))
    cases = np.logical_or.reduce(list(sets.values()))
    numbers.add("App. D", "unique cases in these sets", int(cases.sum()))
    zero = {f: [r for r in RECORDS[STUDENT] if r[f"score_{f}"] == 0] for f in ZERO_FIELDS}
    numbers.add("4.3", "zero scores of the student in five content fields", sum(map(len, zero.values())))
    for field, records in zero.items():
        numbers.add("4.3", f"zero scores, {field}", len(records))

    if texts:
        label = lambda code: {1: "violent", 0: "not violent", -1: "unusable"}[int(code)]
        write_csv(LOCAL / "error_cases.csv", [
            {"id": IDS[i], "comment": texts[IDS[i]], "human_label": label(Y[i]), "student": label(student[i]), "teacher": label(teacher[i]),
             "sets": "; ".join(k for k, mask in sets.items() if mask[i])} for i in np.flatnonzero(cases)])
        write_csv(LOCAL / "zero_scores.csv", [
            {"id": r["id"], "comment": texts[r["id"]], "field": f, "judge_reasoning": r[f"reasoning_{ZERO_FIELDS[f]}"]}
            for f, records in zero.items() for r in records])
    return {}


if __name__ == "__main__":
    from corpus_texts import load
    show(run, load(sys.argv[1]) if len(sys.argv) > 1 else None)
