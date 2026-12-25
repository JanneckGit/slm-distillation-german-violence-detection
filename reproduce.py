# SPDX-License-Identifier: GPL-3.0-only
"""Recompute every results table and every evaluation number of the paper from the logged outputs.

    python reproduce.py                          compare the recomputed values with the published ones in results/
    python reproduce.py --corpus vio_train.csv   also run the steps that need the comment texts; writes files to local/
    python reproduce.py --write                  replace the files in results/ by the recomputed ones
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "analysis"))
import corpus_texts
import errors
import extraction
import robustness
import violence
from common import RESULTS, Numbers, read_csv, write_csv

TOLERANCE = 1.001e-4  # one unit in the fourth decimal, the last digit we store


def same(new, published):
    if new == published:
        return True
    try:
        return abs(float(new) - float(published)) <= TOLERANCE
    except ValueError:
        return False


def compare(filename, rows):
    """List the cells that differ from the published file."""
    if not (RESULTS / filename).exists():
        return ["file is missing"]
    published, new = read_csv(RESULTS / filename), [{k: str(v) for k, v in row.items()} for row in rows]
    if len(new) != len(published) or list(new[0]) != list(published[0]):
        return ["different rows or columns"]
    return [f"row {i + 1}, {column}: {row[column]} instead of {old[column]}"
            for i, (row, old) in enumerate(zip(new, published)) for column in row if not same(row[column], old[column])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", help="path to the official GermEval 2025 file vio_train.csv")
    parser.add_argument("--write", action="store_true", help="overwrite results/ instead of comparing")
    args = parser.parse_args()
    texts = corpus_texts.load(args.corpus) if args.corpus else None

    numbers, corpus_checks = Numbers(), Numbers()
    tables = {**violence.run(numbers), **extraction.run(numbers), **errors.run(numbers, texts), **robustness.run(numbers)}
    tables["text_numbers.csv"] = numbers.rows
    if texts:
        corpus_texts.run(corpus_checks, texts)
        tables["corpus_checks.csv"] = corpus_checks.rows
        corpus_texts.write_local(texts)

    different = 0
    for filename, rows in sorted(tables.items()):
        if args.write:
            write_csv(RESULTS / filename, rows)
            print(f"{filename}: written")
        else:
            differences = compare(filename, rows)
            different += bool(differences)
            print(f"{filename}: " + ("same as published" if not differences else "DIFFERENT\n  " + "\n  ".join(differences)))
    if texts:
        print("local/: gold_annotations.json, training_data.jsonl, outputs_with_comments/, error_cases.csv and zero_scores.csv. They contain "
              "corpus texts, please do not publish them.")
    else:
        print("corpus_checks.csv: skipped, needs --corpus")
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
