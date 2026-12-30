"""Validate a full D1 run without training or loading model weights. Python 3.10+."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics as st
from datetime import datetime
from pathlib import Path

from chen_d1 import COMMIT, MONTHS, ROOT, command

ARCHIVE = ROOT / "results/v2/chen_replication_D1"
# Chen et al., USENIX Security 2023, Table 3, APIGraph, 200 samples per month.
REFERENCE = {"F1": 92.72, "FNR": 9.42, "FPR": 0.48}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def csv_text(rows):
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue()


def analyse(folder):
    def table(name, delimiter="\t"):
        with (folder / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter=delimiter))

    cfg = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    require(cfg["commit"] == COMMIT and not cfg["smoke"], "Expected upstream D1 full run")
    require(cfg["command"][3:] == command(False)[3:], "Unexpected CLI configuration")
    stats, scores = table("chen_stat.csv"), table("chen.csv")
    monthly = table("monthly_f1.csv", ",")
    for rows in (stats, scores):
        require([r["date"] for r in rows] == ["2012-12", *MONTHS], "Check train and test dates")
    require([r["month"] for r in monthly] == MONTHS, "Partial monthly report")
    seen = {m: set() for m in MONTHS[:-1]}
    sizes = {r["date"]: int(r["Total"]) for r in stats}
    for row in table("chen_sample.csv"):
        m, idx = row["date"], int(row["Index"])
        require(m in seen and 0 <= idx < sizes[m] and idx not in seen[m], f"Bad sample {m}/{idx}")
        seen[m].add(idx)
    require(all(len(ids) == 200 for ids in seen.values()), "Monthly budget error")
    log = (folder / "chen.log").read_text(encoding="utf-8")
    starts = re.findall(r"(?m)^([\d:, -]+) - root - INFO - Testing on (\d{4}-\d\d)$", log)
    require([m for _, m in starts] == MONTHS, "Log dates differ")
    stamps = [datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f") for s, _ in starts]
    times = list(map(float, re.findall(r"Training Encoder model time: ([0-9.]+) seconds", log)))
    require(len(times) == 72 and min(times) > 0, "Expected initial training and 71 updates")
    epochs = list(map(int, re.findall(r"INFO - epoch (\d+), b 1024,", log)))
    require(epochs == list(range(1, 251)) + list(range(1, 101))*71, "Unexpected epochs")
    elapsed = float(re.findall(r"time elapsed: ([0-9.]+) seconds", log)[-1])
    rows = []
    for i, m in enumerate(MONTHS):
        raw = stats[i+1]
        tp, tn, fp, fn = (int(raw[k]) for k in ("TP", "TN", "FP", "FN"))
        require(min(tp, tn, fp, fn) >= 0 and tp+tn+fp+fn == sizes[m], f"Counts {m}")
        metrics = dict(F1=2*tp/(2*tp+fp+fn), FNR=fn/(tp+fn), FPR=fp/(fp+tn))
        for k, val in metrics.items():
            require(abs(float(scores[i+1][k])-val) <= 0.00005001, f"{k} mismatch {m}")
        labels = len(seen.get(m, []))
        require(math.isclose(metrics["F1"], float(monthly[i]["F1"])) and
                labels == int(monthly[i]["labels_selected"]), f"Monthly mismatch {m}")
        cycle = update = None
        if i < len(MONTHS)-1:
            cycle = (stamps[i+1]-stamps[i]).total_seconds()
            update = times[i+1]
            require(cycle >= update, f"Clock mismatch {m}")
        rows.append(dict(month=m, samples=sizes[m], TP=tp, TN=tn, FP=fp, FN=fn,
                         **metrics, labels=labels, encoder_s=update, cycle_s=cycle))
    require(sum(sizes.values()) == 320315 and sizes["2012-12"] == 30533, "Wrong D1 population")
    comparison = []
    for k, ref in REFERENCE.items():
        value = 100 * st.mean(r[k] for r in rows)
        comparison.append(dict(metric=k, paper_pct=ref, team_pct=value, delta_pp=value-ref))
    f1 = comparison[0]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    expected = dict(test_months=len(rows), updates=len(seen), labels=sum(r["labels"] for r in rows),
                    initial_train_seconds=times[0], mean_encoder_update_seconds=st.mean(times[1:]),
                    mean_monthly_F1_pct=f1["team_pct"], reference_pct=f1["paper_pct"],
                    difference_pp=f1["delta_pp"], within_2pp=abs(f1["delta_pp"]) <= 2)
    require(summary["mode"] == "full", "Not a full run")
    for k, v in expected.items():
        require(math.isclose(summary[k], v, abs_tol=1e-10), f"Summary mismatch: {k}")
    timing = dict(elapsed_s=elapsed, initial_train_s=times[0], updates=len(seen))
    for key in ("encoder_s", "cycle_s"):
        values = [r[key] for r in rows[:-1]]
        timing[key] = dict(mean=st.mean(values), median=st.median(values), total=round(math.fsum(values), 3),
                           minimum=min(values), maximum=max(values))
    timing["outside_training_s"] = round(elapsed - math.fsum(times), 3)
    return {"monthly.csv": csv_text(rows), "comparison.csv": csv_text(comparison),
            "timing.json": json.dumps(timing, indent=2) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="A different full run with summary.json")
    parser.add_argument("--export", type=Path, help="Save tables in a new directory")
    args = parser.parse_args()
    root = args.run or ARCHIVE / "raw"
    if not args.run:
        for line in (ARCHIVE / "raw.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)
    outputs = analyse(root)
    if not args.run:
        for name, data in outputs.items():
            require((ARCHIVE / name).read_text(encoding="utf-8") == data, f"Derived file: {name}")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, data in outputs.items():
            (args.export / name).write_text(data, encoding="utf-8", newline="\n")
    print("Verified 72 test months, 71 updates, 14200 labels and 7350 epochs.")
    print(outputs["comparison.csv"], outputs["timing.json"])


if __name__ == "__main__":
    main()
