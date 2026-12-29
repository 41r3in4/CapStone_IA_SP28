"""Chạy Random Baseline và B0 trên cùng nguồn dữ liệu Drebin."""

import argparse
import csv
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
from src.evaluation.aut import select_window, summarize


def arguments():
    """Đọc tham số và chọn thư mục theo dataset cùng seed để tránh dùng nhầm kết quả."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", type=int, default=EXPERIMENT["seed"])
    parser.add_argument("--model", choices=["svm", "mlp", "both", "chen"], default=BASELINE["model"])
    parser.add_argument("--epochs", type=int, default=BASELINE["mlp_epochs"], help="Số epoch của MLP")
    parser.add_argument("--splits", type=Path, help="Thư mục có random/ và temporal/")
    parser.add_argument("--output", type=Path, help="Thư mục kết quả mới")
    parser.add_argument("--check-only", action="store_true", help="Kiểm tra ID và mốc thời gian")
    parser.add_argument("--aut24-start", help="Tháng đầu của cửa sổ 24 tháng, dạng YYYY-MM")
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--chen-epochs", type=int, default=250)
    args = parser.parse_args()
    if args.v2:
        if not 0 <= args.seed <= 2**32-1-72:
            parser.error("Seed outside range for monthly stratification")
        if args.check_only and args.model == "both":
            args.model = "svm"
        if args.model not in ("svm","chen") or args.chen_epochs < 1 or args.splits:
            parser.error("V2: choose --model svm or chen and use raw data")
        if args.dataset == "D3" and not args.check_only:
            parser.error("D3 is audit-only")
        suffix = f"_e{args.chen_epochs}" if args.model == "chen" else ""
        args.output = args.output or ROOT/"results/v2"/f"{args.dataset}_{args.model}_s{args.seed}{suffix}"
        return args
    if args.model == "chen":
        parser.error("Chen requires --v2")
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error("Cần epochs dương và seed nguyên trong [0, 2^32).")
    tag = f"{args.dataset}_s{args.seed}"
    args.splits = args.splits or ROOT / EXPERIMENT["splits"] / tag
    args.output = args.output or ROOT / EXPERIMENT["results"] / "b0" / tag
    return args


def load_protocol(args, rows, hashes, year, last):
    """Kiểm tra hai cách chia trên cùng nguồn và cùng tập ID, chống rò rỉ giữa train và test."""
    random_dir, temporal_dir = args.splits / "random", args.splits / "temporal"
    rs = read_json(random_dir / "summary.json")
    ts = read_json(temporal_dir / "summary.json")
    for info, method in [(rs, "stratified_random"), (ts, "monthly_temporal")]:
        if info["method"] != method or info.get("source_sha256") != hashes:
            raise ValueError("Sai loại bộ chia hoặc dữ liệu NPZ đã thay đổi. Tạo lại hai bộ chia.")
    if rs["config"]["seed"] != args.seed:
        raise ValueError("Seed của Random Split khác seed đã chọn.")
    if rs["config"]["deduplicate_vectors"] != ts["config"]["deduplicate_vectors"]:
        raise ValueError("Cần dùng cùng quy tắc lọc vector cho cả hai nhánh.")
    if rs["config"]["validation_size"] or ts["config"]["validation_months"] or ts["config"]["calibration_months"]:
        raise ValueError("Bản mẫu này dùng toàn bộ train ban đầu, không tách thêm tập giữ riêng.")

    # Hai nhánh có quyền dùng cùng mẫu, nhưng trong mỗi nhánh một dòng chỉ được dùng một lần.
    random_seen = np.zeros(len(rows), dtype=bool)
    tr = read_indices(random_dir, "train.csv", rs, rows, random_seen)
    te = read_indices(random_dir, "test.csv", rs, rows, random_seen)
    temporal_seen = np.zeros(len(rows), dtype=bool)
    initial = f"{year}-01to{year}-12"
    base = read_indices(temporal_dir, "train.csv", ts, rows, temporal_seen, initial)
    months = [f"{y}-{m:02d}" for y in range(year + 1, last + 1) for m in range(1, 13)]
    if file_sha256(temporal_dir / "plans.json") != ts["output_sha256"]["plans.json"]:
        raise ValueError("plans.json đã thay đổi.")
    plans = read_json(temporal_dir / "plans.json")
    if [p["test_month"] for p in plans] != months:
        raise ValueError("Sai tháng test. D1 cần 72 tháng, D2 cần 24 tháng liên tiếp.")
    monthly = {}
    for n, plan in enumerate(plans):
        month = plan["test_month"]
        name = f"test/{month}.csv"
        b0 = plan["methods"]["B0"]
        if (plan["test_file"] != name or b0["train_files"] != ["train.csv"]
                or b0["refit_before_test"] != (n == 0)):
            raise ValueError(f"Lịch B0 sai tại {month}")
        monthly[month] = read_indices(temporal_dir, name, ts, rows, temporal_seen, month)
        if len(monthly[month]) != plan["test_samples"]:
            raise ValueError(f"Sai số mẫu tháng {month}")
    if not np.array_equal(random_seen, temporal_seen):
        raise ValueError("Random và B0 đang đánh giá trên hai nguồn mẫu khác nhau.")
    for info in (rs, ts):
        if random_seen.sum() != info["selected"]["samples"]:
            raise ValueError("Thiếu mẫu so với summary.json.")
    if not rs["config"]["deduplicate_vectors"] and not random_seen.all():
        raise ValueError("Có mẫu chưa được phân vào tập nào.")
    print(f"Random train/test = {len(tr)}/{len(te)}. B0 train = {len(base)}.")
    print(f"B0 test = {len(months)} tháng, từ {months[0]} đến {months[-1]}.")
    return {"random": (tr, {"random": te}), "b0": (base, monthly)}, rs, ts


def evaluate(out, name, branch, split, X, y, rows, args):
    """Fit đúng một lần trước vòng lặp. B0 giữ nguyên mô hình qua mọi tháng kiểm thử."""
    train, tests = split
    print(f"Đang chạy {branch} / {name}...", flush=True)
    start = perf_counter()
    model, backend = fit_once(name, X, y, train, args.seed, args.epochs)
    train_s = perf_counter() - start
    results = []
    path = out / f"predictions_{branch}_{name}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "month", "label", "score", "prediction"])
        for window, index in tests.items():
            start = perf_counter()
            score, pred = predict(model, X[index])
            predict_s = perf_counter() - start
            results.append(dict(dataset=args.dataset, seed=args.seed, model=name, backend=backend,
                                method=branch, window=window, samples=len(index), predict_s=predict_s,
                                **measure(y[index], pred)))
            for i, s, p in zip(index, score, pred, strict=True):
                writer.writerow([rows[i]["sample_id"], rows[i]["month"], y[i], s, p])
    return results, dict(backend=backend, train_samples=len(train), train_s=train_s,
                         new_labels=0, update_s=0)


def main():
    """Ghép hai bộ chia, chạy từng mô hình và lưu bảng kết quả cùng cấu hình để tái lập."""
    args = arguments()
    if args.v2:
        return run_v2(args)
    folder, year, last = DATASETS[args.dataset]
    root = ROOT / "data" / folder
    rows, hashes, _ = load_drebin(root)
    splits, rs, ts = load_protocol(args, rows, hashes, year, last)
    window = select_window(list(splits["b0"][1]), args.aut24_start)
    if not window:
        print("D1 chưa chọn cửa sổ 24 tháng. AUT toàn chuỗi vẫn được tính.")
    if args.check_only:
        return
    if args.output.exists():
        raise FileExistsError(f"Chọn --output mới để tránh ghi đè {args.output}")
    X = load_features(root, sorted(f for f in hashes if f.endswith(".npz")), len(rows))
    y = np.array([row["label"] for row in rows], dtype=np.int8)
    args.output.mkdir(parents=True, exist_ok=False)
    models = ["svm", "mlp"] if args.model == "both" else [args.model]
    summary = dict(dataset=args.dataset, seed=args.seed, input_sha256=rs["input_sha256"],
                   split_hashes={k: file_sha256(args.splits / k / "summary.json")
                                 for k in ("random", "temporal")},
                   train_period=ts["pooled_train_period"], test_months=ts["observed_test_months"],
                   deduplicate_vectors=rs["config"]["deduplicate_vectors"],
                   random_test_size=rs["config"]["test_size"], aut24_months=window,
                   features=X.shape[1], preprocessing="raw selected features, CSR float32",
                   python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                   sklearn=sklearn.__version__, mlp_epochs=args.epochs, models={})
    with (args.output / "metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for name in models:
            random_result, rtime = evaluate(args.output, name, "random", splits["random"], X, y, rows, args)
            monthly, btime = evaluate(args.output, name, "b0", splits["b0"], X, y, rows, args)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(random_result[0]))
                writer.writeheader()
            writer.writerows(random_result + monthly)
            stream.flush()
            result = summarize(random_result, monthly, window)
            summary["models"][name] = dict(random=rtime, b0=btime, **result)
            print(name, result, flush=True)
    write_json(args.output / "summary.json", summary)
    print(f"Hoàn tất. Kết quả ở {args.output.resolve()}")


def run_v2(args):
    import pandas as pd
    from src.config import load_config
    from src.datasets.drebin import audit_lamda, clean_v2
    from src.preprocessing.temporal_split import split_v2
    from src.baselines.random_split import matched_v2
    from src.models.svm import LinearSVMModel
    from src.evaluation.schema import validate_prediction_dataframe
    from src.evaluation.metrics import (compute_binary_classification_metrics as metrics,
                                        compute_aut, compute_rolling_12m_aut)

    folder, year, last = DATASETS[args.dataset]
    root = ROOT/"data"/folder
    prep = ROOT/"results/preparation"/args.dataset
    if args.dataset == "D3":
        return audit_lamda(root, prep, args.seed)
    if not args.check_only and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty --output directory")
    X, df = clean_v2(root, year, last, prep)
    split = split_v2(df, load_config("dataset")[args.dataset], args.seed)
    y = df.y_true.to_numpy()
    rt, re = matched_v2(split, y, args.seed)
    manifest = df[["sample_id","period"]].copy()
    manifest["temporal"] = ""
    manifest["random"] = "excluded"
    manifest.loc[rt,"random"] = "train"
    manifest.loc[re,"random"] = "test"
    manifest.loc[split.train_indices,"temporal"] = "train"
    manifest.loc[split.calibration_indices,"temporal"] = "calibration"
    for role, windows in [("validation",split.validation_windows), ("test",split.test_windows),
                          ("monitoring",split.monitoring_windows)]:
        for _,_,ix in windows:
            manifest.loc[ix,"temporal"] = role
    manifest.to_csv(prep/f"split_s{args.seed}.csv", index=False)
    print(manifest.temporal.value_counts(), flush=True)
    if args.check_only:
        return
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty --output directory")
    predictions, rows = [], []
    summary = dict(dataset=args.dataset, model=args.model, seed=args.seed, train_size=len(rt),
                   test_months=len(split.test_windows), protocol="V2")
    for method, train, windows in [("Random",rt,[(0,"RANDOM",re)]),
                                    ("B0",split.train_indices,split.test_windows)]:
        if args.model == "chen":
            from src.models.contrastive import Chen
            model = Chen(args.seed, args.chen_epochs)
            labels = df.family.to_numpy()
            summary.update(epochs=args.chen_epochs, device=model.device)
        else:
            model = LinearSVMModel(seed=args.seed)
            labels = y
        start = perf_counter()
        model.fit(X[train], labels[train])
        summary[method] = dict(train_seconds=perf_counter()-start, backend=type(model.model).__name__)
        threshold = .5 if args.model == "chen" else 0.
        summary[method]["threshold"] = threshold
        if args.model == "chen":
            import torch
            pd.DataFrame(model.history).to_csv(out/f"{method}_training.csv",index=False)
            torch.save(model.model.state_dict(),out/f"{method}.pt")
        if method == "B0":
            val = np.concatenate([ix for _,_,ix in split.validation_windows])
            scores = model.decision_scores(X[val])
            validation = metrics(y[val], scores > threshold, scores)
            summary[method]["validation"] = {k:v for k,v in validation.items() if np.isfinite(v)}
        for i, month, ids in windows:
            start = perf_counter()
            scores = model.decision_scores(X[ids])
            if not np.isfinite(scores).all():
                raise ValueError("Invalid prediction scores")
            pred = (scores > threshold).astype(int)
            elapsed = perf_counter()-start
            predictions.append(pd.DataFrame(dict(dataset=args.dataset, model=args.model, method=method,
                split_type="temporal" if i else "random", seed=args.seed, month=month, month_idx=i,
                sample_id=df.sample_id.to_numpy()[ids], y_true=y[ids], y_pred=pred, y_score=scores)))
            result = metrics(y[ids], pred, scores)
            rows.append(dict(method=method, month=month, predict_seconds=elapsed, **result))
        summary[method]["predicted_positive"] = sum(r["tp"]+r["fp"] for r in rows if r["method"] == method)
        if not summary[method]["predicted_positive"]:
            print(f"WARNING: {method} predicted no positives",flush=True)
    validate_prediction_dataframe(pd.concat(predictions,ignore_index=True)).to_csv(out/"predictions.csv",index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out/"metrics.csv", index=False)
    for key in ("f1","fnr","fpr"):
        values = table[key].tolist()[1:]
        summary["aut_"+key] = compute_aut(values)
        summary["rolling_"+key] = compute_rolling_12m_aut(values, table.month.tolist()[1:])
    summary["random_f1"] = rows[0]["f1"]
    summary["gap"] = summary["random_f1"] - summary["aut_f1"]
    from src.evaluation.aut import stationary_gap_ci
    summary["conditional_gap_ci95"] = stationary_gap_ci(summary["random_f1"],table.f1.tolist()[1:],args.seed)
    write_json(out/"summary.json",summary)
    print(out, summary["gap"])


if __name__ == "__main__":
    # Giới hạn số luồng để tránh máy chạy quá tải khi xử lý nhiều lô nhỏ.
    with threadpool_limits(limits=1):
        main()
