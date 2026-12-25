# SPDX-License-Identifier: GPL-3.0-only
"""Information extraction: Tables 3 and 7, and the numbers of Section 4.2."""
import json

import numpy as np

from common import (B, BASE_7B, CODES, GPT_DETAILED, GPT_SHORT, OSFT_7B, RECORDS, STUDENT, SYSTEMS, TEACHER, TRAINING, Y,
                    ci95, macro_f1, name, p_two_sided, rng_for, show)

FORMAT = ["json_valid", "key_order"]
CONTENT = ["companies", "persons", "locations", "organizations", "groups", "summary", "language", "sentiment", "tonality",
           "adjectives", "spelling_errors", "vulgarity", "slurs", "violence_triggers"]
TABLE_3 = [TEACHER, STUDENT, OSFT_7B, GPT_DETAILED, "phi-4-mini_osft2_epoch3", GPT_SHORT, "qwen2.5-1.5b_osft2_epoch3",
           BASE_7B, "nuextract2-8b_icl", "qwen2.5-1.5b_base_short-prompt"]


def points(system):
    """Points per comment for every comment the judge could score completely."""
    out = {}
    for r in RECORDS[system]:
        fields = [r[f"score_{f}"] for f in FORMAT + CONTENT + ["violence_detection"]]
        if None in fields:
            continue
        out[r["id"]] = (float(sum(fields[2:16])), float(sum(fields[:2])), float(fields[16]))
        assert sum(out[r["id"]]) == r["score_total"]
    return out


POINTS = {s: points(s) for s in SYSTEMS}


def mean_ci(values, rng):
    values = np.asarray(values)
    return ci95(values[rng.integers(0, len(values), size=(B, len(values)))].mean(axis=1))


def score(system):
    content, fmt, violence = (np.array(v) for v in zip(*POINTS[system].values()))
    rng = rng_for(system)
    c_low, c_high = mean_ci(content, rng)  # content is drawn before format; the order matters for the intervals
    f_low, f_high = mean_ci(fmt, rng)
    r = lambda x: round(float(x), 3)
    valid = np.mean([rec["score_json_valid"] == 2 for rec in RECORDS[system]])
    return {"system": name(system), "content": r(content.mean()), "content_ci_low": r(c_low), "content_ci_high": r(c_high),
            "format": r(fmt.mean()), "format_ci_low": r(f_low), "format_ci_high": r(f_high), "violence": r(violence.mean()),
            "total": round(float((content + fmt + violence).mean()), 2), "n": len(content), "valid_json_percent": round(100 * float(valid), 1)}


def paired(first, second, part):
    ids = [i for i in POINTS[first] if i in POINTS[second]]
    draw = rng_for(first, second).integers(0, len(ids), size=(B, len(ids)))
    a, b = (np.array([POINTS[s][i][part] for i in ids]) for s in (first, second))
    diff = a[draw].mean(axis=1) - b[draw].mean(axis=1)
    return {"value": float(a.mean() - b.mean()), "ci": ci95(diff), "p": p_two_sided(diff), "n": len(ids)}


def run(numbers):
    rows = {s: score(s) for s in SYSTEMS}
    order = sorted(SYSTEMS, key=lambda s: -macro_f1(Y[CODES[s] >= 0], CODES[s][CODES[s] >= 0] == 1))  # as in Table 6
    table_3 = [{k: rows[s][k] for k in ("system", "content", "format", "violence", "total")} for s in TABLE_3]

    for other in (GPT_DETAILED, GPT_SHORT, BASE_7B, TEACHER, OSFT_7B):
        for part, label in ((0, "content"), (1, "format")):
            numbers.add("4.2", f"{label} difference, {name(STUDENT)} minus {name(other)}", **paired(STUDENT, other, part))
    small = lambda group: [rows[s]["valid_json_percent"] for s in SYSTEMS if SYSTEMS[s]["group"] == group and s.startswith(("phi", "qwen2.5-1.5b"))]
    numbers.add("4.2", "valid JSON (%), untrained small models, highest", str(max(small("prompted"))))
    numbers.add("4.2", "valid JSON (%), trained small models, range", f"{min(small('trained'))} to {max(small('trained'))}")
    for s in (BASE_7B, "qwen2.5-7b_base_short-prompt"):
        numbers.add("4.2", f"valid JSON (%), {name(s)}", str(rows[s]["valid_json_percent"]))

    gold = [json.loads(r["output"]) for r in RECORDS[TEACHER]]
    numbers.add("3.3", "training annotations", len(TRAINING))
    numbers.add("3.3", "training annotations labeled violent", sum(a["violence_detection"] == "true" for a in TRAINING), n=len(TRAINING))
    for label, annotations in (("gold", gold), ("training", TRAINING)):
        numbers.add("Ethics", f"{label} annotations that name a person", sum(bool(a["persons"]) for a in annotations), n=len(annotations))
    return {"table3_judge_scores_main_systems.csv": table_3, "table7_judge_scores_all_systems.csv": [rows[s] for s in order]}


if __name__ == "__main__":
    show(run)
