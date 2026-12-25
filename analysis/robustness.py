# SPDX-License-Identifier: GPL-3.0-only
"""Robustness: Table 5 and the other numbers of Appendix E, except the near-duplicate check."""
import numpy as np

from common import (CODES, GPT_DETAILED, GPT_SHORT, IDS, STUDENT, TEACHER, TRAINED, Y, ci95, macro_f1, name, paired_test,
                    show)

SPLITS = 500
B_SPLIT = 2_000


def select(half):
    """Trained variant with the highest macro-F1 on one half (each on its own usable answers)."""
    best, best_f1 = None, -1.0
    for s in TRAINED:
        code = CODES[s][half]
        value = float(macro_f1(Y[half][code >= 0], code[code >= 0] == 1))
        if value > best_f1:
            best, best_f1 = s, value
    return best


def split_half(selected, halves, reference, strict):
    deltas, significant = [], []
    for split, (student, held_out) in enumerate(zip(selected, halves)):
        a, b = CODES[student][held_out], CODES[reference][held_out]
        use = np.ones(len(a), bool) if strict else (a >= 0) & (b >= 0)
        y, a, b = Y[held_out][use], a[use] == 1, b[use] == 1
        draw = np.random.default_rng([12345, split]).integers(0, len(y), size=(B_SPLIT, len(y)))
        low, high = ci95(macro_f1(y[draw], a[draw]) - macro_f1(y[draw], b[draw]))
        deltas.append(round(float(macro_f1(y, a) - macro_f1(y, b)), 4))  # rounded before the 0.03 threshold
        significant.append(not low <= 0 <= high)
    d, sig = np.array(deltas), np.array(significant)
    percent = lambda mask: round(100 * float(mask.mean()), 1)
    return {"mode": "strict" if strict else "both answered", "reference": name(reference), "median_delta": round(float(np.median(d)), 4),
            "reference_ahead_percent": percent(d < -0.03), "student_ahead_percent": percent(d > 0.03),
            "reference_significant_percent": percent(sig & (d < 0)), "student_significant_percent": percent(sig & (d > 0))}


def run(numbers):
    orders = [np.random.default_rng(split).permutation(len(IDS)) for split in range(SPLITS)]
    selected = [select(order[:250]) for order in orders]
    halves = [order[250:] for order in orders]
    table_5 = [split_half(selected, halves, ref, strict) for strict in (False, True) for ref in (TEACHER, GPT_DETAILED, GPT_SHORT)]
    numbers.add("App. E", "splits that select a smaller model (%)", f"{100 * np.mean([not s.startswith('qwen2.5-7b') for s in selected]):.1f}")

    t = paired_test(STUDENT, TEACHER)
    numbers.add("App. E", "student minus teacher pipeline, macro-F1", t["delta"], ci=t["ci"], p=t["p"], n=t["n"])
    numbers.add("App. E", "bootstrap standard error of this difference", t["se"])
    numbers.add("4.1, App. E", "minimum detectable effect (80% power, two-sided 5%)", (1.9599639845400545 + 0.8416212335729143) * t["se"])
    for margin in (0.03, 0.05, 0.08):
        inside = t["ci"][0] > -margin and t["ci"][1] < margin
        numbers.add("App. E", f"equivalent within +/-{margin:.2f}", "yes" if inside else "no")
    for reference in (GPT_DETAILED, GPT_SHORT):
        t = paired_test(STUDENT, reference, strict=True)
        numbers.add("App. E", f"strict test, student minus {name(reference)}", t["delta"], ci=t["ci"], p=t["p"], n=t["n"])
        numbers.add("App. E", f"strict McNemar b/c, student vs. {name(reference)}", f"{t['b']}/{t['c']}", p=t["p_mcnemar"], n=t["n"])
    return {"table5_split_half.csv": table_5}


if __name__ == "__main__":
    show(run)
