"""Run Linear SVM and MLP baselines on synthetic CSV or NPZ dataset folders (Random vs Temporal split)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.linear_svm import LinearSVMModel
from src.mlp_model import MLPModel
from src.synthetic_data import (
    apply_scaler,
    fit_train_only_scaler,
    generate_synthetic_csv,
    load_synthetic_csv,
)


def compute_aut(values):
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.mean((arr[:-1] + arr[1:]) / 2.0))


def _extract_matrix(obj):
    if sparse.issparse(obj):
        return obj.toarray().astype(np.float32)
    arr = np.asarray(obj)
    if arr.dtype == object and arr.ndim == 0 and sparse.issparse(arr.item()):
        return arr.item().toarray().astype(np.float32)
    return arr.astype(np.float32)


def _infer_month_from_name(filename: str):
    m = re.search(r"(\d{4}-\d{2})", filename)
    return m.group(1) if m else filename


def _to_binary_labels(y: np.ndarray) -> np.ndarray:
    """Chuyển nhãn (bao gồm trường hợp chứa chỉ số họ mã độc) sang nhị phân: 0 = lành tính, 1 = độc hại."""
    y_arr = np.asarray(y).reshape(-1)
    return (y_arr > 0).astype(int)


def _deduplicate_samples(ids, months, y, X):
    """Khử trùng lặp theo vector đặc trưng + nhãn bằng blake2b để chạy nhanh trên tập lớn."""
    if len(X) <= 1:
        return ids, months, y, X

    X_cont = np.ascontiguousarray(X, dtype=np.float32)
    seen = set()
    keep_idx = []
    for i in range(len(X_cont)):
        h = hashlib.blake2b(X_cont[i].tobytes(), digest_size=16).digest()
        key = (h, int(y[i]))
        if key not in seen:
            seen.add(key)
            keep_idx.append(i)

    idx_arr = np.asarray(keep_idx, dtype=np.int64)
    return ids[idx_arr], months[idx_arr], y[idx_arr], X_cont[idx_arr]


def load_npz_folder(folder_path: Path):
    """Đọc toàn bộ file .npz trong thư mục (D1 / D2) và gom thành (ids, months, y, X)."""
    npz_files = sorted(folder_path.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Không tìm thấy file .npz nào trong thư mục: {folder_path}")

    print(f"[INFO] Đang đọc {len(npz_files)} file .npz từ '{folder_path}'...", file=sys.stderr, flush=True)
    all_ids, all_months, all_y, all_X = [], [], [], []

    for idx_f, npz_file in enumerate(npz_files, start=1):
        with np.load(npz_file, allow_pickle=True) as data:
            keys = set(data.files)

            x_key = next(
                (k for k in ["X_train", "X", "x", "features", "feat", "X_test"] if k in keys),
                None,
            )
            y_key = next(
                (k for k in ["y_train", "y", "labels", "label", "y_test"] if k in keys),
                None,
            )
            m_key = next(
                (k for k in ["months", "month", "timestamps", "dates", "ym"] if k in keys),
                None,
            )
            id_key = next(
                (k for k in ["ids", "sample_ids", "sha256", "hashes"] if k in keys),
                None,
            )

            if x_key is None or y_key is None:
                raise KeyError(
                    f"File {npz_file.name} thiếu key đặc trưng/nhãn. Các key hiện có: {sorted(keys)}"
                )

            X_part = _extract_matrix(data[x_key])
            if X_part.ndim == 1:
                X_part = X_part.reshape(-1, 1)
            y_part = _to_binary_labels(data[y_key])
            n_samples = len(y_part)

            if m_key is not None:
                m_raw = np.asarray(data[m_key]).reshape(-1)
                months_part = np.array([str(val)[:7] for val in m_raw], dtype=str)
            else:
                inferred = _infer_month_from_name(npz_file.name)
                months_part = np.array([inferred] * n_samples, dtype=str)

            if id_key is not None:
                ids_part = np.asarray(data[id_key]).reshape(-1).astype(str)
            else:
                ids_part = np.array([f"{npz_file.stem}_{i}" for i in range(n_samples)], dtype=str)

            all_ids.append(ids_part)
            all_months.append(months_part)
            all_y.append(y_part)
            all_X.append(X_part)

        if idx_f % 10 == 0 or idx_f == len(npz_files):
            print(f"[INFO] Đã nạp {idx_f}/{len(npz_files)} file ({npz_file.name})", file=sys.stderr, flush=True)

    ids = np.concatenate(all_ids)
    months = np.concatenate(all_months)
    y = np.concatenate(all_y)
    X = np.vstack(all_X)

    print(f"[INFO] Khử trùng lặp trên {len(X)} mẫu...", file=sys.stderr, flush=True)
    ids, months, y, X = _deduplicate_samples(ids, months, y, X)
    print(f"[INFO] Còn lại {len(X)} mẫu sau khử trùng lặp (malware={int((y == 1).sum())}, benign={int((y == 0).sum())}).", file=sys.stderr, flush=True)

    order = np.argsort(months, kind="mergesort")
    return ids[order], months[order], y[order], X[order]


def load_dataset_any(data_file: Path, seed: int = 42):
    if data_file.is_dir():
        return load_npz_folder(data_file)
    if not data_file.exists():
        if data_file.suffix.lower() == ".csv":
            generate_synthetic_csv(data_file, seed=seed)
        else:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu tại: {data_file}")
    ids, months, y, X, _ = load_synthetic_csv(data_file)
    return ids, months, _to_binary_labels(y), X


def evaluate_temporal(model_name, model, ids, months, y, X, train_months, test_months, out_dir):
    train_mask = np.isin(months, train_months)
    center, scale = fit_train_only_scaler(X[train_mask])
    X_scaled = apply_scaler(X, center, scale)

    start = time.perf_counter()
    model.fit(X_scaled[train_mask], y[train_mask])
    train_seconds = time.perf_counter() - start

    monthly_rows = []
    pred_rows = []
    for month in test_months:
        idx = np.flatnonzero(months == month)
        if len(idx) == 0:
            continue
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_scaled[idx])
        else:
            scores = model.decision_scores(X_scaled[idx])
        preds = model.predict(X_scaled[idx])
        f1 = float(f1_score(y[idx], preds, zero_division=0))
        monthly_rows.append({"month": str(month), "samples": int(len(idx)), "f1": round(f1, 4)})
        for sid, label, sc, pr in zip(ids[idx], y[idx], scores, preds):
            pred_rows.append(
                {
                    "sample_id": str(sid),
                    "month": str(month),
                    "label": int(label),
                    "score": float(sc),
                    "prediction": int(pr),
                }
            )

    with (out_dir / f"predictions_{model_name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "month", "label", "score", "prediction"])
        writer.writeheader()
        writer.writerows(pred_rows)

    aut_f1 = compute_aut([r["f1"] for r in monthly_rows])
    return {
        "model": model_name,
        "train_seconds": round(train_seconds, 4),
        "aut_f1": round(aut_f1, 4) if aut_f1 is not None else None,
        "monthly": monthly_rows,
    }


def evaluate_random(model, y, X, seed=42):
    _, counts = np.unique(y, return_counts=True)
    strat = y if (len(counts) >= 2 and np.min(counts) >= 2) else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=strat)
    center, scale = fit_train_only_scaler(X_tr)
    model.fit(apply_scaler(X_tr, center, scale), y_tr)
    preds = model.predict(apply_scaler(X_te, center, scale))
    return round(float(f1_score(y_te, preds, zero_division=0)), 4)


def run_all(
    data_path="data/synthetic_demo.csv",
    output_dir="runs/baseline_demo",
    seed=42,
    train_months_count=12,
):
    data_file = Path(data_path)
    ids, months, y, X = load_dataset_any(data_file, seed=seed)

    unique_months = sorted(set(months))
    if len(unique_months) <= train_months_count:
        raise ValueError(
            f"Số tháng ({len(unique_months)}) phải lớn hơn train_months_count ({train_months_count})."
        )

    train_months = unique_months[:train_months_count]
    test_months = unique_months[train_months_count:]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Đang chạy Random Split & Temporal Split cho Linear SVM và MLP...", file=sys.stderr, flush=True)
    svm_random_f1 = evaluate_random(LinearSVMModel(seed=seed), y, X, seed=seed)
    mlp_random_f1 = evaluate_random(MLPModel(X.shape[1], hidden_dim=32, seed=seed), y, X, seed=seed)

    svm_temporal = evaluate_temporal(
        "linear_svm", LinearSVMModel(seed=seed), ids, months, y, X, train_months, test_months, out_dir
    )
    mlp_temporal = evaluate_temporal(
        "mlp", MLPModel(X.shape[1], hidden_dim=32, seed=seed), ids, months, y, X, train_months, test_months, out_dir
    )

    summary = {
        "data_path": str(data_file),
        "total_samples": int(len(y)),
        "num_features": int(X.shape[1]),
        "train_months": f"{train_months[0]}..{train_months[-1]}",
        "test_months": f"{test_months[0]}..{test_months[-1]}",
        "random_split_f1": {"linear_svm": svm_random_f1, "mlp": mlp_random_f1},
        "temporal_split": {"linear_svm": svm_temporal, "mlp": mlp_temporal},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[INFO] Đã ghi kết quả tại: {out_dir / 'summary.json'}", file=sys.stderr, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Linear SVM & MLP baselines on CSV or NPZ data")
    parser.add_argument("--data", default="data/synthetic_demo.csv", help="Path to CSV file or NPZ folder")
    parser.add_argument("--output", default="runs/baseline_demo", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--train-months", type=int, default=12, help="Number of initial training months")
    args = parser.parse_args()
    summary = run_all(args.data, args.output, args.seed, args.train_months)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
