"""B1: huấn luyện lại từ đầu hằng tháng hoặc mỗi sáu tháng trên Temporal Split."""

import argparse
import csv
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.baselines.random_split import file_sha256, load_drebin, write_json
from src.config import BASELINE, DATASETS, EXPERIMENT, ROOT
from src.datasets.drebin import load_features, read_indices, read_json
from src.evaluation.metrics import measure
from src.models.training import fit_once, predict
from src.evaluation.aut import aut, select_window

METHODS = {"B1_monthly": 1, "B1_6monthly": 6}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, default=EXPERIMENT["seed"])
    parser.add_argument("--model", choices=["svm", "mlp", "both"], default=BASELINE["model"])
    parser.add_argument("--method", choices=[*METHODS, "both"], default=BASELINE["method"])
    parser.add_argument("--epochs", type=int, default=BASELINE["mlp_epochs"], help="Số epoch MLP mỗi lần fit")
    parser.add_argument("--splits", type=Path, help="Thư mục cha chứa temporal/ như B0")
    parser.add_argument("--b0", type=Path, help="Thư mục kết quả B0 để kiểm tra và so sánh")
    parser.add_argument("--aut24-start", help="Tháng đầu của 24 tháng liên tiếp, YYYY-MM")
    parser.add_argument("--output", type=Path, help="Thư mục mới, tránh ghi đè")
    parser.add_argument("--check-only", action="store_true", help="Kiểm tra đầu vào, không huấn luyện")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error("Cần epochs dương và seed nguyên trong [0, 2^32).")
    tag = f"{args.dataset}_s{args.seed}"
    args.splits = args.splits or ROOT / EXPERIMENT["splits"] / tag
    args.output = args.output or ROOT / EXPERIMENT["results"] / "b1" / tag
    return args


def check_schedule(plans, months):
    """Tính lịch độc lập để chặn cả file thừa, tháng tương lai và sai kỳ cập nhật."""
    if [p["test_month"] for p in plans] != months:
        raise ValueError("Thiếu tháng, sai thứ tự hoặc sai khoảng kiểm thử.")
    files = [f"test/{m}.csv" for m in months]
    for i, plan in enumerate(plans):
        if plan["test_file"] != files[i]:
            raise ValueError(f"Sai file kiểm thử tại {months[i]}")
        for method, step in METHODS.items():
            rule = plan["methods"][method]
            cutoff = i - i % step
            if (rule["train_files"] != ["train.csv", *files[:cutoff]]
                    or rule["refit_before_test"] is not (i == cutoff)):
                raise ValueError(f"Sai lịch hoặc dữ liệu train {method} tại {months[i]}")


def load_temporal(folder, rows, hashes, year, last):
    """Chỉ đọc nhánh Temporal theo thời gian, dùng lại phép đối chiếu CSV và NPZ của B0."""
    info = read_json(folder / "summary.json")
    cfg = info["config"]
    if info["method"] != "monthly_temporal" or info["source_sha256"] != hashes:
        raise ValueError("Sai bộ chia hoặc nguồn NPZ đã thay đổi.")
    if cfg["validation_months"] or cfg["calibration_months"]:
        raise ValueError("Cần dùng trọn năm đầu như B0.")
    if file_sha256(folder / "plans.json") != info["output_sha256"]["plans.json"]:
        raise ValueError("Checksum plans.json không khớp.")
    plans = read_json(folder / "plans.json")
    months = [f"{y}-{m:02d}" for y in range(year + 1, last + 1) for m in range(1, 13)]
    check_schedule(plans, months)
    seen = np.zeros(len(rows), dtype=bool)
    initial = f"{year}-01to{year}-12"
    indices = {"train.csv": read_indices(folder, "train.csv", info, rows, seen, initial)}
    if {rows[i]["label"] for i in indices["train.csv"]} != {0, 1}:
        raise ValueError("Train ban đầu phải có đủ hai lớp.")
    for plan in plans:
        name = plan["test_file"]
        indices[name] = read_indices(folder, name, info, rows, seen, plan["test_month"])
        if len(indices[name]) != plan["test_samples"]:
            raise ValueError(f"Sai số mẫu trong {name}")
    if seen.sum() != info["selected"]["samples"] or (not cfg["deduplicate_vectors"] and not seen.all()):
        raise ValueError("Tập chia thiếu mẫu hoặc không khớp với summary.json.")
    return info, plans, indices


def compute_aut(results, window):
    """Giữ AUT24 trống nếu D1 chưa chọn cửa sổ, hoặc nếu thiếu điểm hợp lệ."""
    f1 = {r["window"]: r["f1"] for r in results}
    return dict(aut_f1_full=aut(list(f1.values())), aut_f1_24=aut([f1[m] for m in window]),
                aut_fnr_full=aut([r["fnr"] for r in results]))


def compare_reference(args, models, split_hash, plans, indices, rows, window):
    """Đối chiếu B0 theo từng dòng và tính lại AUT cho đúng cửa sổ đang dùng."""
    if not args.b0:
        return {}
    ref = read_json(args.b0 / "summary.json")
    if (ref["dataset"] != args.dataset or ref["seed"] != args.seed
            or ref["split_hashes"]["temporal"] != split_hash):
        raise ValueError("B0 và B1 phải dùng cùng dataset, seed và Temporal Split.")
    if "mlp" in models and ref["mlp_epochs"] != args.epochs:
        raise ValueError(f"B0 dùng --epochs {ref['mlp_epochs']}. Hãy khớp số epoch cho MLP.")
    if ref["aut24_months"] and ref["aut24_months"] != window:
        raise ValueError("Cửa sổ AUT24 khác B0. Kiểm tra --aut24-start.")
    references = {}
    for name in models:
        if name not in ref["models"]:
            raise ValueError(f"Thiếu mô hình {name} trong B0.")
        model = ref["models"][name]
        baseline = model["b0"]
        if (baseline["train_samples"] != len(indices["train.csv"])
                or baseline["new_labels"] or baseline["update_s"]):
            raise ValueError("Cấu hình B0 không hợp lệ.")
        path = args.b0 / f"predictions_b0_{name}.csv"
        results = []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = csv.DictReader(stream, strict=True)
            for plan in plans:
                truth, predictions = [], []
                for i in indices[plan["test_file"]]:
                    record = next(records, None)
                    if (record is None or record["sample_id"] != rows[i]["sample_id"]
                            or record["month"] != plan["test_month"]
                            or record["label"] != str(rows[i]["label"])
                            or record["prediction"] not in ("0", "1")):
                        raise ValueError(f"Dự đoán B0 không khớp dòng nguồn {i} trong {path}")
                    truth.append(rows[i]["label"])
                    predictions.append(int(record["prediction"]))
                results.append(dict(window=plan["test_month"],
                                    **measure(np.array(truth), np.array(predictions))))
            if next(records, None) is not None:
                raise ValueError(f"Thừa dòng trong {path}")
        totals = compute_aut(results, window)
        for key in ["aut_f1_full", "aut_fnr_full"] + (["aut_f1_24"] if ref["aut24_months"] else []):
            old, new = model["b0_" + key], totals[key]
            if old != new and (old is None or new is None or not math.isclose(old, new, abs_tol=1e-12)):
                raise ValueError(f"Không tái lập được {key} của B0 {name}.")
        references[name] = dict(**totals, train_s=baseline["train_s"], backend=baseline["backend"],
                                predictions_sha256=file_sha256(path))
        print(f"B0 {name}: ID, nhãn, tháng và AUT khớp.")
    return references


def difference(value, baseline):
    return None if value is None or baseline is None else value - baseline


def evaluate(args, name, method, plans, indices, rows, X, y, window, reference):
    """Mỗi nhánh có mô hình riêng. Chỉ fit lại trên các file đã được phép trong plans.json."""
    history, results = [], []
    trained = len(indices["train.csv"])
    used = received = 0
    path = args.output / f"predictions_{method.lower()}_{name}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "month", "label", "score", "prediction"])
        for n, plan in enumerate(plans):
            month = plan["test_month"]
            rule = plan["methods"][method]
            fresh, update_s, initial_s = 0, 0.0, 0.0
            if rule["refit_before_test"]:
                # Mốc đầu là fit ban đầu. Các mốc sau fit mới từ toàn bộ lịch sử.
                train = np.concatenate([indices[f] for f in rule["train_files"]])
                fresh = len(train) - trained
                trained = len(train)
                used += fresh
                if used != received:
                    raise ValueError(f"Lỗi đếm nhãn lịch sử tại {month}")
                start = perf_counter()
                model, backend = fit_once(name, X, y, train, args.seed, args.epochs)
                elapsed = perf_counter() - start
                if reference and backend != reference["backend"]:
                    raise ValueError("Backend của B1 khác B0.")
                if n == 0:
                    initial_s = elapsed
                else:
                    update_s = elapsed
                history.append(dict(dataset=args.dataset, seed=args.seed, model=name, method=method,
                                    window=month, event="initial" if not n else "refit",
                                    last_train_file=rule["train_files"][-1], train_samples=trained,
                                    new_labels=fresh, fit_s=elapsed))
                print(f"{name} {method} {month}: train={trained}, +{fresh} nhãn, {elapsed:.2f}s",
                      flush=True)

            # Không chuyển nhãn tháng này vào model. Chỉ chấm sau khi đã dự đoán.
            index = indices[plan["test_file"]]
            start = perf_counter()
            score, pred = predict(model, X[index])
            predict_s = perf_counter() - start
            for i, s, p in zip(index, score, pred, strict=True):
                writer.writerow([rows[i]["sample_id"], month, y[i], s, p])
            received += len(index)
            results.append(dict(dataset=args.dataset, seed=args.seed, model=name, backend=backend,
                                method=method, window=month, samples=len(index),
                                train_samples=trained, new_labels=fresh, labels_received=len(index),
                                initial_train_s=initial_s, update_s=update_s, predict_s=predict_s,
                                **measure(y[index], pred)))

    stats = compute_aut(results, window)
    totals = dict(dataset=args.dataset, seed=args.seed, model=name, method=method, backend=backend,
                  test_months=len(results), fit_count=len(history), refit_count=len(history)-1,
                  initial_train_s=history[0]["fit_s"], update_s=sum(r["update_s"] for r in results),
                  predict_s=sum(r["predict_s"] for r in results), new_labels=used,
                  labels_received=received, labels_unused=received-used, **stats)
    for key in ("aut_f1_full", "aut_f1_24"):
        totals["b0_" + key] = reference.get(key)
        totals["delta_" + key] = difference(stats[key], reference.get(key))
    return results, history, totals


def write_table(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    args = arguments()
    if not args.check_only and args.output.exists():
        raise FileExistsError(f"Chọn --output mới để tránh ghi đè {args.output}")
    folder, year, last = DATASETS[args.dataset]
    root = ROOT / "data" / folder
    temporal = args.splits / "temporal"
    models = ["svm", "mlp"] if args.model == "both" else [args.model]
    methods = list(METHODS) if args.method == "both" else [args.method]
    rows, hashes, _ = load_drebin(root)
    info, plans, indices = load_temporal(temporal, rows, hashes, year, last)
    months = [p["test_month"] for p in plans]
    window = select_window(months, args.aut24_start)
    split_hash = file_sha256(temporal / "summary.json")
    print(f"{args.dataset}: train={len(indices['train.csv'])}, test={len(months)} tháng "
          f"({months[0]} đến {months[-1]}).")
    if not window:
        print("Chưa chọn cửa sổ D1. AUT24 sẽ để trống.")
    for method in methods:
        fits = sum(p["methods"][method]["refit_before_test"] for p in plans)
        print(f"{method}: {fits} lần fit/model, gồm {fits - 1} lần huấn luyện lại.")
    refs = compare_reference(args, models, split_hash, plans, indices, rows, window)
    if not refs:
        print("Không có --b0. Bỏ qua đối chiếu dự đoán B0 và để trống các cột so sánh.")
    if args.check_only:
        print("Kiểm tra thành công. Chưa huấn luyện.")
        return

    X = load_features(root, sorted(f for f in hashes if f.endswith(".npz")), len(rows))
    y = np.array([r["label"] for r in rows], dtype=np.int8)
    args.output.mkdir(parents=True, exist_ok=False)
    all_metrics, all_history, comparison = [], [], []
    for name in models:
        for method in methods:
            results, history, totals = evaluate(args, name, method, plans, indices, rows, X, y,
                                                window, refs.get(name, {}))
            all_metrics.extend(results)
            all_history.extend(history)
            comparison.append(totals)
    write_table(args.output / "metrics.csv", all_metrics)
    write_table(args.output / "training_history.csv", all_history)
    write_table(args.output / "comparison.csv", comparison)
    summary = dict(dataset=args.dataset, seed=args.seed, models=models, methods=methods,
                   input_sha256=info["input_sha256"], temporal_summary_sha256=split_hash,
                   plans_sha256=info["output_sha256"]["plans.json"],
                   deduplicate_vectors=info["config"]["deduplicate_vectors"],
                   train_period=info["pooled_train_period"], initial_samples=len(indices["train.csv"]),
                   test_months=len(months), aut24_months=window, features=X.shape[1],
                   python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                   sklearn=sklearn.__version__, mlp_epochs=args.epochs, b0=refs, results=comparison,
                   code_sha256={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in [
                       *sorted((ROOT / "src").rglob("*.py")),
                       *sorted((ROOT / "configs").glob("*.yaml")),
                       ROOT / "driftlab/metrics.py", ROOT / "driftlab/drebin.py"]},
                   output_sha256={p.name: file_sha256(p) for p in sorted(args.output.glob("*.csv"))})
    write_json(args.output / "summary.json", summary)
    print(f"Hoàn tất. Kết quả ở {args.output.resolve()}")


if __name__ == "__main__":
    try:
        with threadpool_limits(limits=1):
            main()
    except (OSError, ValueError, KeyError, csv.Error) as error:
        sys.exit(f"Lỗi B1: {error}")
