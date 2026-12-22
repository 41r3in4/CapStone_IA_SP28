"""Validate Random and B0 predictions for a run with both models."""
import argparse
import csv
import json
from itertools import chain, zip_longest
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield row["sample_id"], row["month"], row["label"]



def verify(split, result):
    s = json.loads((result/"summary.json").read_text(encoding="utf-8-sig"))
    months = {"D2": 24, "D1": 72}[s["dataset"]]
    with (result/"metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2*(months+1):
        raise SystemExit("Wrong metrics row count")
    for row in rows:
        if sum(int(row[k]) for k in ("tp","fp","tn","fn")) != int(row["samples"]):
            raise SystemExit(f"Wrong sample count: {row}")
    for branch in ("random", "b0"):
        files = [split/"random/test.csv"] if branch == "random" else sorted((split/"temporal/test").glob("*.csv"))
        windows = ["random"] if branch == "random" else [p.stem for p in files]
        expected = chain.from_iterable(records(path) for path in files)
        svm = records(result/f"predictions_{branch}_svm.csv")
        mlp = records(result/f"predictions_{branch}_mlp.csv")
        n = 0
        for n, (test, a, b) in enumerate(zip_longest(expected, svm, mlp), 1):
            if not (test == a == b):
                raise SystemExit(f"Mismatch {branch} row {n}")
        for name in ("svm","mlp"):
            part = [r for r in rows if r["method"] == branch and r["model"] == name]
            if [r["window"] for r in part] != windows or not n or sum(int(r["samples"]) for r in part) != n:
                raise SystemExit(f"Wrong test windows or counts: {branch} {name}")
            b0 = s["models"][name]["b0"]
            if b0["new_labels"] != 0 or b0["update_s"] != 0:
                raise SystemExit(f"Unexpected B0 update: {name}")
        print(s["dataset"], s["seed"], branch, n, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.splits, args.output)
