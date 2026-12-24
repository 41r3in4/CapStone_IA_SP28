"""Kiểm tra lại CSV và chi phí từ thư mục kết quả B1, không huấn luyện."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import EXPERIMENT, ROOT


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, strict=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def ratio(a, b):
    return a / b if b else None


def area(values):
    if len(values) > 1 and None not in values:
        return (sum(values) - 0.5 * (values[0] + values[-1])) / (len(values) - 1)


def same(a, b):
    if a in ("", None) or b in ("", None):
        return a in ("", None) and b in ("", None)
    return math.isclose(float(a), float(b), abs_tol=1e-12)


def verify(out, splits=None):
    s = load(out / "summary.json")
    tag = f"{s['dataset']}_s{s['seed']}"
    folder = (splits or ROOT / EXPERIMENT["splits"] / tag) / "temporal"
    check(sha(folder / "summary.json") == s["temporal_summary_sha256"], "Sai Temporal Split")
    manifest = load(folder / "summary.json")
    for name, digest in s["output_sha256"].items():
        check(Path(name).name == name and sha(out/name) == digest, f"File đã thay đổi: {name}")
    for name, digest in manifest["output_sha256"].items():
        if name == "plans.json" or name == "train.csv" or name.startswith("test/"):
            check(sha(folder/name) == digest, f"Tập chia đã thay đổi: {name}")
    plans = load(folder / "plans.json")
    months = [p["test_month"] for p in plans]
    initial = sum(1 for _ in records(folder/"train.csv"))
    check(initial == s["initial_samples"], "Sai số mẫu năm đầu")
    check(len(months) == s["test_months"] == {"D1": 72, "D2": 24}[s["dataset"]], "Sai số tháng")
    metrics = list(records(out / "metrics.csv"))
    history = list(records(out / "training_history.csv"))
    comparison = list(records(out / "comparison.csv"))
    check(len(comparison) == len(s["models"]) * len(s["methods"]), "Sai số dòng so sánh")
    check(len(metrics) == len(comparison) * len(months), "Sai số dòng chỉ số")
    expected_fits = 0
    for model in s["models"]:
        for method in s["methods"]:
            step = {"B1_monthly": 1, "B1_6monthly": 6}[method]
            key = f"{tag} {model} {method}"

            def subset(table):
                return [r for r in table if r["model"] == model and r["method"] == method]

            scores = subset(metrics)
            fits = subset(history)
            totals = subset(comparison)
            check(len(totals) == 1, key)
            total = totals[0]
            check([r["window"] for r in scores] == months, f"Sai tháng: {key}")
            check([r["window"] for r in fits] == months[::step], f"Sai lần fit: {key}")
            expected_fits += len(fits)
            stream = records(out / f"predictions_{method.lower()}_{model}.csv")
            n_seen = n_used = 0
            f1, fnr = {}, []
            for i, (plan, r) in enumerate(zip(plans, scores, strict=True)):
                month = plan["test_month"]
                desc = f"{key} {month}"
                fresh = 0
                if i % step == 0:
                    fresh = n_seen - n_used
                    n_used = n_seen
                    event = fits[i//step]
                    check(event["event"] == ("initial" if i == 0 else "refit")
                          and int(event["new_labels"]) == fresh
                          and int(event["train_samples"]) == initial + n_used
                          and same(event["fit_s"], r["initial_train_s" if i == 0 else "update_s"]),
                          f"Sai lịch sử fit: {desc}")
                check(int(r["new_labels"]) == fresh and int(r["train_samples"]) == initial + n_used,
                      f"Sai train hoặc nhãn mới: {desc}")
                if i == 0 or i % step:
                    check(float(r["update_s"]) == 0, f"Sai thời gian cập nhật: {desc}")
                counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
                for test in records(folder / plan["test_file"]):
                    pred = next(stream, None)
                    check(pred is not None and all(pred[k] == test[k] for k in ("sample_id","month","label")),
                          f"Sai ID, tháng hoặc nhãn: {desc}")
                    score = float(pred["score"])
                    label = int(score > 0) if model == "svm" else int(score >= 0.5)
                    check(math.isfinite(score) and label == int(pred["prediction"]), f"Sai dự đoán: {desc}")
                    counts[("t" if label == int(test["label"]) else "f") + ("p" if label else "n")] += 1
                n = sum(counts.values())
                check(n == int(r["samples"]) == int(r["labels_received"]) == plan["test_samples"]
                      and all(counts[k] == int(r[k]) for k in counts), f"Sai ma trận nhầm lẫn: {desc}")
                n_seen += n
                tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
                f1[month] = ratio(2*tp, 2*tp+fp+fn)
                fnr.append(ratio(fn, tp+fn))
                check(same(r["f1"], f1[month]) and same(r["fnr"], fnr[-1])
                      and same(r["precision"], ratio(tp, tp+fp)) and same(r["recall"], ratio(tp, tp+fn))
                      and same(r["fpr"], ratio(fp, fp+tn)), f"Sai chỉ số: {desc}")
            check(next(stream, None) is None, f"Thừa dự đoán: {key}")
            expected = dict(aut_f1_full=area(list(f1.values())), aut_fnr_full=area(fnr),
                            aut_f1_24=area([f1[m] for m in s["aut24_months"]]),
                            new_labels=n_used, labels_received=n_seen, labels_unused=n_seen-n_used,
                            fit_count=len(fits), refit_count=len(fits)-1, initial_train_s=fits[0]["fit_s"],
                            update_s=sum(float(r["fit_s"]) for r in fits[1:]),
                            predict_s=sum(float(r["predict_s"]) for r in scores))
            for k in ("aut_f1_full", "aut_f1_24"):
                base = s["b0"].get(model, {}).get(k)
                expected["b0_" + k] = base
                expected["delta_" + k] = None if None in (base, expected[k]) else expected[k] - base
            summary = subset(s["results"])
            check(len(summary) == 1, key)
            for k, value in expected.items():
                check(same(total[k], value) and same(summary[0][k], value), f"Sai {k}: {key}")
            print(f"OK {key}: {n_seen} dự đoán, {len(fits)} lần fit, {n_used} nhãn mới đã dùng.")
    check(len(history) == expected_fits, "Thừa dòng trong training_history.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Thư mục kết quả đã chạy xong")
    parser.add_argument("--splits", type=Path, help="Thư mục cha chứa temporal/")
    args = parser.parse_args()
    try:
        verify(args.output, args.splits)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(1, f"Lỗi xác minh: {error}\n")
