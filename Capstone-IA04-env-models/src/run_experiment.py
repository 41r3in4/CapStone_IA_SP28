"""Run Linear SVM and MLP baselines on synthetic CSV or NPZ dataset folders (Random vs Temporal split)."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from src.dataset_stats import compute_dataset_stats, save_dataset_stats
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.linear_svm import LinearSVMModel
from src.mlp_model import MLPModel
from src.synthetic_data import (
    generate_synthetic_csv,
    load_synthetic_csv,
)


def compute_aut(values):
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.mean((arr[:-1] + arr[1:]) / 2.0))


def fit_scaler_chunked(X, row_indices=None, chunk_size=1024):
    idx_all = np.arange(X.shape[0]) if row_indices is None else np.asarray(row_indices)
    n, d = len(idx_all), X.shape[1]
    if n == 0:
        return np.zeros(d, dtype=np.float32), np.ones(d, dtype=np.float32)

    mean = np.zeros(d, dtype=np.float64)
    m2 = np.zeros(d, dtype=np.float64)
    count = 0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sel = idx_all[start:end]
        blk = np.asarray(X[sel], dtype=np.float64)
        b_count = blk.shape[0]
        if b_count == 0:
            del blk
            continue
        new_count = count + b_count
        b_mean = blk.mean(axis=0)
        delta = b_mean - mean
        mean = mean + delta * (b_count / new_count)
        b_m2 = ((blk - b_mean) ** 2).sum(axis=0)
        m2 = m2 + b_m2 + (delta ** 2) * (count * b_count / new_count)
        count = new_count
        del blk, b_mean, delta, b_m2

    var = m2 / max(count, 1)
    scale = np.sqrt(var).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    del m2, var
    gc.collect()
    return mean.astype(np.float32), scale


def apply_scaler_chunked(X, center, scale, row_indices=None, chunk_size=1024):
    idx_all = np.arange(X.shape[0]) if row_indices is None else np.asarray(row_indices)
    n, d = len(idx_all), X.shape[1]
    out = np.empty((n, d), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sel = idx_all[start:end]
        blk = np.asarray(X[sel], dtype=np.float32)
        out[start:end] = (blk - center) / scale
        del blk
    return out


def _fit_model_from_indices(model_name, model, X, y_sub, row_indices, center, scale, chunk_size=1024):
    idx_arr = np.asarray(row_indices)
    if model_name == "linear_svm" and X.shape[1] >= 5000 and len(idx_arr) >= 5000:
        from sklearn.linear_model import SGDClassifier

        classes = np.array([0, 1], dtype=np.int8)
        alpha = 1.0 / max(getattr(model, "c", 1.0) * len(idx_arr), 1.0)
        sgd = SGDClassifier(
            loss="hinge",
            penalty="l2",
            alpha=alpha,
            max_iter=1,
            tol=None,
            random_state=getattr(model, "seed", 42),
            n_jobs=1,
        )
        n_epochs = min(max(int(getattr(model, "max_iter", 1000) // 100), 5), 20)
        rng = np.random.default_rng(getattr(model, "seed", 42))
        for _ in range(n_epochs):
            perm = rng.permutation(len(idx_arr))
            for start in range(0, len(perm), chunk_size):
                end = min(start + chunk_size, len(perm))
                p_sel = perm[start:end]
                blk = np.asarray(X[idx_arr[p_sel]], dtype=np.float32)
                blk_s = sparse.csr_matrix((blk - center) / scale)
                sgd.partial_fit(blk_s, y_sub[p_sel], classes=classes)
                del blk, blk_s, p_sel
        model._use_sgd = True
        model.model = sgd
        gc.collect()
        return model

    X_s = apply_scaler_chunked(X, center, scale, row_indices=idx_arr, chunk_size=chunk_size)
    model.fit(X_s, y_sub)
    del X_s
    gc.collect()
    return model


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
    y_arr = np.asarray(y).reshape(-1)
    return (y_arr > 0).astype(np.int8)


def _deduplicate_samples(ids, months, y, X):
    n = len(X)
    if n <= 1:
        return ids, months, y, X

    seen = set()
    keep_idx = []
    for i in range(n):
        h = hashlib.blake2b(np.asarray(X[i], dtype=np.float32).tobytes(), digest_size=16).digest()
        key = (h, int(y[i]))
        if key not in seen:
            seen.add(key)
            keep_idx.append(i)
        if (i + 1) % 25000 == 0 or (i + 1) == n:
            print(f"[INFO] Đã kiểm tra trùng lặp {i + 1}/{n} mẫu...", file=sys.stderr, flush=True)

    if len(keep_idx) == n:
        del seen, keep_idx
        gc.collect()
        return ids, months, y, X

    idx_arr = np.asarray(keep_idx, dtype=np.int64)
    del seen, keep_idx
    ids_out = ids[idx_arr]
    months_out = months[idx_arr]
    y_out = y[idx_arr]
    X_out = np.ascontiguousarray(X[idx_arr], dtype=np.float32)
    del ids, months, y, X, idx_arr
    gc.collect()
    return ids_out, months_out, y_out, X_out


def load_npz_folder(folder_path: Path):
    npz_files = sorted(folder_path.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Không tìm thấy file .npz nào trong thư mục: {folder_path}")

    print(f"[INFO] Đang đọc {len(npz_files)} file .npz từ '{folder_path}'...", file=sys.stderr, flush=True)
    all_ids, all_months, all_y, all_X = [], [], [], []
    total_rows = 0
    num_cols = None

    for idx_f, npz_file in enumerate(npz_files, start=1):
        with np.load(npz_file, allow_pickle=True) as data:
            keys = set(data.files)
            x_key = next((k for k in ["X_train", "X", "x", "features", "feat", "X_test"] if k in keys), None)
            y_key = next((k for k in ["y_train", "y", "labels", "label", "y_test"] if k in keys), None)
            m_key = next((k for k in ["months", "month", "timestamps", "dates", "ym"] if k in keys), None)
            id_key = next((k for k in ["ids", "sample_ids", "sha256", "hashes"] if k in keys), None)

            if x_key is None or y_key is None:
                raise KeyError(f"File {npz_file.name} thiếu key đặc trưng/nhãn. Các key hiện có: {sorted(keys)}")

            X_part = _extract_matrix(data[x_key])
            if X_part.ndim == 1:
                X_part = X_part.reshape(-1, 1)
            if num_cols is None:
                num_cols = X_part.shape[1]
            elif X_part.shape[1] != num_cols:
                raise ValueError(f"Lệch số cột ở file {npz_file.name}: {X_part.shape[1]} so với {num_cols}.")

            y_part = _to_binary_labels(data[y_key])
            n_samples = len(y_part)
            total_rows += n_samples

            if m_key is not None:
                m_raw = np.asarray(data[m_key]).reshape(-1)
                months_part = np.array([str(val)[:7] for val in m_raw], dtype=str)
                del m_raw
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

        if idx_f % 5 == 0 or idx_f == len(npz_files):
            print(f"[INFO] Đã nạp {idx_f}/{len(npz_files)} file ({npz_file.name})", file=sys.stderr, flush=True)

    print(f"[INFO] Đang gộp ma trận đặc trưng ({total_rows} x {num_cols})...", file=sys.stderr, flush=True)
    ids = np.concatenate(all_ids)
    del all_ids
    months = np.concatenate(all_months)
    del all_months
    y = np.concatenate(all_y)
    del all_y

    X = np.empty((total_rows, num_cols), dtype=np.float32)
    pos = 0
    while all_X:
        arr = all_X.pop(0)
        cnt = arr.shape[0]
        X[pos:pos + cnt] = arr
        pos += cnt
        del arr
    del all_X
    gc.collect()
    print(f"[INFO] Đã gộp xong X={X.shape}, y={y.shape}.", file=sys.stderr, flush=True)

    print(f"[INFO] Khử trùng lặp trên {len(X)} mẫu...", file=sys.stderr, flush=True)
    ids, months, y, X = _deduplicate_samples(ids, months, y, X)
    print(
        f"[INFO] Còn lại {len(X)} mẫu sau khử trùng lặp (malware={int((y == 1).sum())}, benign={int((y == 0).sum())}).",
        file=sys.stderr,
        flush=True,
    )

    order = np.argsort(months, kind="mergesort")
    ids = ids[order]
    months = months[order]
    y = y[order]
    X_sorted = np.ascontiguousarray(X[order], dtype=np.float32)
    del X, order
    gc.collect()
    return ids, months, y, X_sorted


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


def _to_memmap(X: np.ndarray, mem_path: Path):
    mm = np.memmap(mem_path, dtype=np.float32, mode="w+", shape=X.shape)
    for start in range(0, X.shape[0], 2048):
        end = min(start + 2048, X.shape[0])
        mm[start:end] = X[start:end]
    mm.flush()
    del X
    gc.collect()
    return mm


def _save_model_summary(out_dir: Path, model_name: str, base_meta: dict, random_f1: float, temporal_res: dict):
    payload = {
        **base_meta,
        "random_split_f1": {model_name: random_f1},
        "temporal_split": {model_name: temporal_res},
    }
    (out_dir / f"summary_{model_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def merge_model_summaries(out_dir: Path):
    svm_path = out_dir / "summary_linear_svm.json"
    mlp_path = out_dir / "summary_mlp.json"
    if not (svm_path.exists() and mlp_path.exists()):
        raise FileNotFoundError("Cần cả summary_linear_svm.json và summary_mlp.json để gộp summary.json.")

    svm_data = json.loads(svm_path.read_text(encoding="utf-8"))
    mlp_data = json.loads(mlp_path.read_text(encoding="utf-8"))

    merged = {
        **svm_data,
        "random_split_f1": {
            "linear_svm": svm_data["random_split_f1"]["linear_svm"],
            "mlp": mlp_data["random_split_f1"]["mlp"],
        },
        "temporal_split": {
            "linear_svm": svm_data["temporal_split"]["linear_svm"],
            "mlp": mlp_data["temporal_split"]["mlp"],
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def evaluate_temporal(
    model_name,
    model,
    ids,
    months,
    y,
    X,
    train_months,
    test_months,
    out_dir,
    max_train_samples=None,
    seed=42,
):
    print(f"[INFO] Temporal Split -> {model_name}: fit scaler & train...", file=sys.stderr, flush=True)
    train_idx = np.flatnonzero(np.isin(months, train_months))
    if max_train_samples is not None and len(train_idx) > max_train_samples:
        rng = np.random.default_rng(seed)
        train_idx = np.sort(rng.choice(train_idx, size=int(max_train_samples), replace=False))
        print(f"[INFO] Temporal Split -> {model_name}: giới hạn train còn {len(train_idx)} mẫu.", file=sys.stderr, flush=True)

    center, scale = fit_scaler_chunked(X, row_indices=train_idx)

    start = time.perf_counter()
    _fit_model_from_indices(model_name, model, X, y[train_idx], train_idx, center, scale)
    train_seconds = time.perf_counter() - start
    del train_idx
    gc.collect()

    pred_csv = out_dir / f"predictions_{model_name}.csv"
    monthly_rows = []

    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "month", "label", "score", "prediction"])
        writer.writeheader()

        for month in test_months:
            idx = np.flatnonzero(months == month)
            if len(idx) == 0:
                continue
            X_m_s = apply_scaler_chunked(X, center, scale, row_indices=idx)
            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(X_m_s)
            else:
                scores = model.decision_scores(X_m_s)
            preds = model.predict(X_m_s)
            del X_m_s

            f1 = float(f1_score(y[idx], preds, zero_division=0))
            monthly_rows.append({"month": str(month), "samples": int(len(idx)), "f1": round(f1, 4)})

            for sid, label, sc, pr in zip(ids[idx], y[idx], scores, preds):
                writer.writerow(
                    {
                        "sample_id": str(sid),
                        "month": str(month),
                        "label": int(label),
                        "score": float(sc),
                        "prediction": int(pr),
                    }
                )
            del idx, scores, preds
            gc.collect()

    del center, scale, model
    gc.collect()

    aut_f1 = compute_aut([r["f1"] for r in monthly_rows])
    print(
        f"[INFO] Temporal Split -> {model_name}: xong (train={train_seconds:.2f}s, aut_f1={aut_f1}).",
        file=sys.stderr,
        flush=True,
    )
    return {
        "model": model_name,
        "train_seconds": round(train_seconds, 4),
        "aut_f1": round(aut_f1, 4) if aut_f1 is not None else None,
        "monthly": monthly_rows,
    }


def evaluate_random(model_name, model, y, X, seed=42, max_train_samples=None):
    print(f"[INFO] Random Split -> {model_name}: đang chạy...", file=sys.stderr, flush=True)
    _, counts = np.unique(y, return_counts=True)
    strat = y if (len(counts) >= 2 and np.min(counts) >= 2) else None
    all_idx = np.arange(len(y), dtype=np.int64)
    tr_idx, te_idx = train_test_split(all_idx, test_size=0.2, random_state=seed, stratify=strat)
    del all_idx, counts, strat
    gc.collect()

    if max_train_samples is not None and len(tr_idx) > max_train_samples:
        rng = np.random.default_rng(seed)
        tr_idx = np.sort(rng.choice(tr_idx, size=int(max_train_samples), replace=False))
        print(f"[INFO] Random Split -> {model_name}: giới hạn tập train còn {len(tr_idx)} mẫu.", file=sys.stderr, flush=True)

    center, scale = fit_scaler_chunked(X, row_indices=tr_idx)
    _fit_model_from_indices(model_name, model, X, y[tr_idx], tr_idx, center, scale)
    del tr_idx
    gc.collect()

    X_te_s = apply_scaler_chunked(X, center, scale, row_indices=te_idx)
    del center, scale
    preds = model.predict(X_te_s)
    del X_te_s, model
    gc.collect()

    score = round(float(f1_score(y[te_idx], preds, zero_division=0)), 4)
    del preds, te_idx
    gc.collect()
    print(f"[INFO] Random Split -> {model_name}: xong (f1={score}).", file=sys.stderr, flush=True)
    return score


def run_all(
    data_path="data/synthetic_demo.csv",
    output_dir="runs/baseline_demo",
    seed=42,
    train_months_count=12,
    start_month=None,
    end_month=None,
    max_train_samples=None,
    models=("linear_svm", "mlp"),
):
    selected_models = [m.strip().lower() for m in models if m.strip()]
    valid_models = {"linear_svm", "mlp"}
    invalid = [m for m in selected_models if m not in valid_models]
    if invalid or not selected_models:
        raise ValueError(f"Model không hợp lệ: {invalid}. Chỉ hỗ trợ: linear_svm, mlp")

    data_file = Path(data_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_path = out_dir / "_tmp_X_matrix.dat"

    ids, months, y, X_ram = load_dataset_any(data_file, seed=seed)

    mask = np.ones(len(months), dtype=bool)
    if start_month is not None:
        mask &= months >= str(start_month)
    if end_month is not None:
        mask &= months <= str(end_month)

    if not np.all(mask):
        ids = ids[mask]
        months = months[mask]
        y = y[mask]
        X_filt = np.ascontiguousarray(X_ram[mask], dtype=np.float32)
        del X_ram
        X_ram = X_filt
        del X_filt
    del mask
    gc.collect()

    unique_months = sorted(set(months))
    if len(unique_months) <= train_months_count:
        del X_ram
        raise ValueError(
            f"Số tháng ({len(unique_months)}) phải lớn hơn train_months_count ({train_months_count})."
        )

    train_months = unique_months[:train_months_count]
    test_months = unique_months[train_months_count:]
    num_features = int(X_ram.shape[1])
    total_samples = int(len(y))

    base_meta = {
        "data_path": str(data_file),
        "total_samples": total_samples,
        "num_features": num_features,
        "allowed_month_range": f"{unique_months[0]}..{unique_months[-1]}",
        "train_months_count": int(train_months_count),
        "train_months": f"{train_months[0]}..{train_months[-1]}",
        "test_months": f"{test_months[0]}..{test_months[-1]}",
        "max_train_samples": int(max_train_samples) if max_train_samples is not None else None,
    }

    random_scores = {}
    temporal_results = {}

    X = _to_memmap(X_ram, mem_path)
    try:
        print(
            f"[INFO] Đang chạy Random Split & Temporal Split cho: {', '.join(selected_models)}...",
            file=sys.stderr,
            flush=True,
        )
        if "linear_svm" in selected_models:
            svm_random_f1 = evaluate_random(
                "linear_svm", LinearSVMModel(seed=seed), y, X, seed=seed, max_train_samples=max_train_samples
            )
            svm_temporal = evaluate_temporal(
                "linear_svm", LinearSVMModel(seed=seed), ids, months, y, X, train_months, test_months, out_dir,
                max_train_samples=max_train_samples, seed=seed,
            )
            random_scores["linear_svm"] = svm_random_f1
            temporal_results["linear_svm"] = svm_temporal
            _save_model_summary(out_dir, "linear_svm", base_meta, svm_random_f1, svm_temporal)

        if "mlp" in selected_models:
            mlp_random_f1 = evaluate_random(
                "mlp", MLPModel(num_features, hidden_dim=32, seed=seed), y, X, seed=seed, max_train_samples=max_train_samples
            )
            mlp_temporal = evaluate_temporal(
                "mlp", MLPModel(num_features, hidden_dim=32, seed=seed), ids, months, y, X, train_months, test_months, out_dir,
                max_train_samples=max_train_samples, seed=seed,
            )
            random_scores["mlp"] = mlp_random_f1
            temporal_results["mlp"] = mlp_temporal
            _save_model_summary(out_dir, "mlp", base_meta, mlp_random_f1, mlp_temporal)

        summary = {
            **base_meta,
            "random_split_f1": random_scores,
            "temporal_split": temporal_results,
        }
        if set(selected_models) == valid_models:
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[INFO] Đã ghi kết quả tại: {out_dir / 'summary.json'}", file=sys.stderr, flush=True)
        else:
            print(
                f"[INFO] Đã ghi kết quả riêng tại: {out_dir / ('summary_' + selected_models[0] + '.json')}",
                file=sys.stderr,
                flush=True,
            )
        return summary
    finally:
        del X
        gc.collect()
        if mem_path.exists():
            try:
                mem_path.unlink()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Run Linear SVM & MLP baselines on CSV or NPZ data")
    parser.add_argument("--data", default="data/synthetic_demo.csv", help="Path to CSV file or NPZ folder")
    parser.add_argument("--output", default="runs/baseline_demo", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--train-months", type=int, default=12, help="Number of initial training months")
    parser.add_argument("--start-month", default=None, help="Earliest allowed month (e.g. 2012-01)")
    parser.add_argument("--end-month", default=None, help="Latest allowed month (e.g. 2018-12)")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap on training samples to bound RAM/runtime",
    )
    parser.add_argument(
        "--models",
        default="linear_svm,mlp",
        help="Comma-separated models to run: linear_svm, mlp (default: linear_svm,mlp)",
    )
    args = parser.parse_args()
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    summary = run_all(
        args.data,
        args.output,
        args.seed,
        args.train_months,
        args.start_month,
        args.end_month,
        args.max_train_samples,
        models=model_list,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()