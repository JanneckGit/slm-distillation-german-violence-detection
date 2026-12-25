# SPDX-License-Identifier: GPL-3.0-only
"""Violence detection: Tables 1, 2 and 6, and the numbers of Section 4.1."""
import numpy as np

from common import (B, BASE_7B, CODES, GPT_DETAILED, GPT_SHORT, LABELS, OSFT_7B, RECORDS, STUDENT, SYSTEMS, TEACHER,
                    TRAINED, Y, ci95, counts, f1, macro_f1, name, paired_test, rng_for, show)

TABLE_1 = [TEACHER, STUDENT, GPT_DETAILED, OSFT_7B, "phi-4-mini_osft1_epoch3", "qwen2.5-1.5b_sft_epoch2", GPT_SHORT,
           "nuextract2-8b", "qwen2.5-7b_base_short-prompt", BASE_7B, "nuextract2-8b_icl", "nuextract2-2b",
           "qwen2.5-1.5b_base_short-prompt"]
TABLE_2 = [(STUDENT, BASE_7B), (STUDENT, GPT_SHORT), (STUDENT, GPT_DETAILED), (STUDENT, TEACHER), (STUDENT, OSFT_7B),
           ("phi-4-mini_osft1_epoch3", "phi-4-mini_sft_epoch2")]


def score(system):
    used = CODES[system] >= 0
    y, pred = Y[used], CODES[system][used] == 1
    draw = rng_for(system).integers(0, len(y), size=(B, len(y)))
    (pos, macro), (pos_draws, macro_draws) = f1(y, pred), f1(y[draw], pred[draw])
    (macro_low, macro_high), (pos_low, pos_high) = ci95(macro_draws), ci95(pos_draws)
    tp, fp, fn, tn = (int(v) for v in counts(y, pred))
    r = lambda x: round(float(x), 4)
    return {"system": name(system), "macro_f1": r(macro), "ci_low": r(macro_low), "ci_high": r(macro_high),
            "positive_f1": r(pos), "positive_ci_low": r(pos_low), "positive_ci_high": r(pos_high), "n": len(y),
            "recall": r(tp / (tp + fn)), "precision": r(tp / (tp + fp)) if tp + fp else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def run(numbers):
    rows = {s: score(s) for s in SYSTEMS}
    ranked = sorted(rows.values(), key=lambda r: -r["macro_f1"])
    table_1 = [{k: rows[s][k] for k in ("system", "macro_f1", "ci_low", "ci_high", "n")} for s in TABLE_1]
    table_2 = []
    for a, b in TABLE_2:
        t = paired_test(a, b)
        table_2.append({"first": name(a), "second": name(b), "n": t["n"], "delta_macro_f1": round(t["delta"], 4),
                        "ci_low": round(t["ci"][0], 4), "ci_high": round(t["ci"][1], 4), "p_bootstrap": round(t["p"], 4),
                        "b": t["b"], "c": t["c"], "p_mcnemar": round(t["p_mcnemar"], 4)})

    for s in (STUDENT, GPT_DETAILED, GPT_SHORT):
        unusable = CODES[s] < 0
        numbers.add("4.1", f"unusable answers, {name(s)}", int(unusable.sum()), n=500)
        numbers.add("4.1", f"macro-F1 in the strict check, {name(s)}", float(macro_f1(Y, CODES[s] == 1)), n=500)
    for s in (STUDENT, GPT_SHORT):
        numbers.add("4.1", f"false alarms / missed violent comments, {name(s)}", f"{rows[s]['FP']} / {rows[s]['FN']}")
    errors = [(r["error"], LABELS[r["id"]]) for s in (GPT_DETAILED, GPT_SHORT) for r in RECORDS[s] if r["status"] != "OK"]
    numbers.add("4.1", "rejected GPT-4.1 requests, both prompts", len(errors))
    numbers.add("4.1", "of these, HTTP 400", sum("400 Client Error" in e for e, _ in errors))
    numbers.add("4.1", "of these, comments labeled violent", sum(violent for _, violent in errors))
    gap = (CODES[GPT_DETAILED] < 0) & (CODES[STUDENT] >= 0)
    numbers.add("4.1", "student macro-F1 where GPT-4.1 (detailed) fails", float(macro_f1(Y[gap], CODES[STUDENT][gap] == 1)), n=int(gap.sum()))
    numbers.add("4.1", "trained 7B variants above the GermEval baseline (0.690)",
                sum(rows[s]["macro_f1"] > 0.690 for s in TRAINED if s.startswith("qwen2.5-7b")), n=9)
    families = {}
    for s in TRAINED:
        families.setdefault(s.rsplit("_", 1)[0], []).append(rows[s]["macro_f1"])
    numbers.add("4.1", "model-method combinations that peak at the last epoch", sum(v[2] == max(v) for v in families.values()), n=len(families))
    seconds = lambda s: float(np.mean([r["duration_sec"] for r in RECORDS[s]]))
    for s in (STUDENT, GPT_DETAILED, GPT_SHORT):
        numbers.add("5", f"mean seconds per request, {name(s)}", seconds(s))
    stamps = sorted(r["timestamp"] for s in SYSTEMS for r in RECORDS[s] if r["timestamp"])
    numbers.add("3.5", "first and last logged request to the evaluated systems", f"{stamps[0][:10]} to {stamps[-1][:10]}")
    return {"table1_violence_main_systems.csv": table_1, "table2_paired_tests.csv": table_2,
            "table6_violence_all_systems.csv": ranked}


if __name__ == "__main__":
    show(run)
