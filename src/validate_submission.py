"""Check a submission file before uploading it.

python src/validate_submission.py outputs/submission.csv [--data-dir DIR]

A rejected file does not use up an upload, but a wrong-but-valid one does,
so this also prints the label mix to compare with the training data.
"""
import argparse
import sys

import pandas as pd

from data_io import LABELS, find_data_dir


def validate(sub_path, data_dir=None):
    errors = []
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    test = pd.read_csv(find_data_dir(data_dir) / "test_machines.csv", dtype=str)
    if list(sub.columns) != ["id", "label"]:
        errors.append(f"columns must be exactly id,label (got {list(sub.columns)})")
        return errors, sub
    if len(sub) != len(test):
        errors.append(f"expected {len(test)} rows, got {len(sub)}")
    dup = sub["id"].duplicated()
    if dup.any():
        errors.append(f"{dup.sum()} duplicated ids, e.g. {sub.loc[dup, 'id'].iloc[0]}")
    missing = set(test["id"]) - set(sub["id"])
    extra = set(sub["id"]) - set(test["id"])
    if missing:
        errors.append(f"{len(missing)} test ids missing")
    if extra:
        errors.append(f"{len(extra)} ids not in the test set")
    bad = ~sub["label"].isin(LABELS)
    if bad.any():
        errors.append(f"{bad.sum()} rows with an unknown label, e.g. '{sub.loc[bad, 'label'].iloc[0]}'")
    return errors, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    errors, sub = validate(a.submission, a.data_dir)
    if errors:
        print("NOT READY:\n  " + "\n  ".join(errors))
        sys.exit(1)
    print(f"OK: {len(sub)} rows, ids match the test set, labels valid")
    print(sub["label"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
