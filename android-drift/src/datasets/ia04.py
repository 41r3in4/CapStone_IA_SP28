"""IA04 data loader for numeric NPZ files or a synthetic features CSV."""
import gc
import hashlib
from pathlib import Path
import re
import sys

import numpy as np

from src.datasets.synthetic_data import load_synthetic_csv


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
        if npz_file.stat().st_size < 200 and npz_file.read_bytes().startswith(b"version https://git-lfs"):
            raise ValueError(f"{npz_file} is a Git LFS pointer. Run git lfs pull before loading NPZ data.")
        with np.load(npz_file, allow_pickle=False) as data:
            keys = set(data.files)
            x_key = next((k for k in ["X_train", "X", "x", "features", "feat", "X_test"] if k in keys), None)
            y_key = next((k for k in ["y_train", "y", "labels", "label", "y_test"] if k in keys), None)
            m_key = next((k for k in ["months", "month", "timestamps", "dates", "ym"] if k in keys), None)
            id_key = next((k for k in ["ids", "sample_ids", "sha256", "hashes"] if k in keys), None)

            if x_key is None or y_key is None:
                raise KeyError(f"File {npz_file.name} thiếu key đặc trưng/nhãn. Các key hiện có: {sorted(keys)}")

            X_part = np.asarray(data[x_key], dtype=np.float32)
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


def load_dataset_any(data_file: Path):
    if data_file.is_dir():
        return load_npz_folder(data_file)
    ids, months, y, X, _ = load_synthetic_csv(data_file)
    return ids, months, _to_binary_labels(y), X
