"""Generate and load synthetic or real (CSV / CSR) monthly binary Android feature datasets."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def generate_synthetic_csv(
    output_path="data/synthetic_demo.csv",
    n_months=24,
    samples_per_month=250,
    n_features=64,
    malware_rate=0.10,
    seed=42,
):
    """Create a synthetic binary Drebin-like dataset with gradual concept drift.

    The first 12 months represent the initial distribution; subsequent months
    gradually shift malware-indicative features to simulate concept drift.
    """
    if n_features < 8:
        raise ValueError("n_features must be at least 8")

    rng = np.random.default_rng(seed)
    fieldnames = ["sample_id", "month", "y_true"] + [f"f_{j:03d}" for j in range(n_features)]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    q = max(2, n_features // 4)
    start_year, start_month = 2020, 1

    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for t in range(n_months):
            year = start_year + (start_month - 1 + t) // 12
            month_num = (start_month - 1 + t) % 12 + 1
            month_str = f"{year:04d}-{month_num:02d}"

            n_mal = max(1, int(round(samples_per_month * malware_rate)))
            n_ben = samples_per_month - n_mal
            y = np.array([0] * n_ben + [1] * n_mal, dtype=int)
            rng.shuffle(y)

            p_ben = np.full(n_features, 0.10, dtype=np.float64)
            p_ben[:q] = 0.25

            drift = max(0.0, (t - 11) / max(1, n_months - 12))
            p_mal = np.full(n_features, 0.10, dtype=np.float64)
            p_mal[q : 2 * q] = 0.78 - 0.58 * drift
            p_mal[2 * q : 3 * q] = 0.12 + 0.68 * drift

            X = np.zeros((samples_per_month, n_features), dtype=int)
            ben_mask = y == 0
            mal_mask = y == 1
            X[ben_mask] = (rng.random((int(ben_mask.sum()), n_features)) < p_ben).astype(int)
            X[mal_mask] = (rng.random((int(mal_mask.sum()), n_features)) < p_mal).astype(int)

            for i in range(samples_per_month):
                rec = {
                    "sample_id": f"syn_{month_str}_{i:04d}",
                    "month": month_str,
                    "y_true": int(y[i]),
                }
                for j in range(n_features):
                    rec[f"f_{j:03d}"] = int(X[i, j])
                writer.writerow(rec)
    return out


def load_synthetic_csv(csv_path, as_sparse=False):
    """Load CSV into sample_ids, months, y_true, feature matrix X, and feature names.

    Accepts either `y_true` or legacy `label` as the target column name.
    """
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        feature_cols = [c for c in fieldnames if c.startswith("f_")]
        if not feature_cols:
            raise ValueError("No feature columns starting with 'f_' found")

        label_col = "y_true" if "y_true" in fieldnames else "label"
        if label_col not in fieldnames:
            raise ValueError("CSV must contain either 'y_true' or 'label' column")

        ids, months, labels, rows = [], [], [], []
        for idx, row in enumerate(reader):
            ids.append(row.get("sample_id") or f"row_{idx:06d}")
            months.append(row["month"])
            labels.append(int(row[label_col]))
            rows.append([float(row[c]) for c in feature_cols])

    X = np.array(rows, dtype=np.float32)
    if as_sparse:
        X = sparse.csr_matrix(X)
    return (
        np.array(ids, dtype=str),
        np.array(months, dtype=str),
        np.array(labels, dtype=int),
        X,
        feature_cols,
    )


def save_csr_dataset(output_dir, sample_ids, months, y, X, feature_names=None):
    """Save a sparse binary/numeric feature dataset in CSR format (matrix.npz + metadata.csv)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_csr = sparse.csr_matrix(X, dtype=np.float32)
    sparse.save_npz(out / "matrix.npz", X_csr)

    with (out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "month", "y_true"])
        writer.writeheader()
        for sid, month, label in zip(sample_ids, months, y):
            writer.writerow({"sample_id": str(sid), "month": str(month), "y_true": int(label)})

    if feature_names is None:
        feature_names = [f"f_{j:05d}" for j in range(X_csr.shape[1])]
    (out / "features.json").write_text(json.dumps(list(feature_names), indent=2), encoding="utf-8")
    return out


def load_csr_dataset(dataset_dir):
    """Load a high-dimensional CSR dataset (e.g., D1/D2 Drebin) without densifying."""
    root = Path(dataset_dir)
    X_csr = sparse.load_npz(root / "matrix.npz").tocsr().astype(np.float32)

    ids, months, labels = [], [], []
    with (root / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        label_col = "y_true" if "y_true" in fieldnames else "label"
        if label_col not in fieldnames or "month" not in fieldnames:
            raise ValueError("metadata.csv must contain 'month' and 'y_true' (or 'label')")
        for idx, row in enumerate(reader):
            ids.append(row.get("sample_id") or f"row_{idx:06d}")
            months.append(row["month"])
            labels.append(int(row[label_col]))

    if X_csr.shape[0] != len(labels):
        raise ValueError(
            f"Row count mismatch: matrix has {X_csr.shape[0]} rows, metadata has {len(labels)}"
        )

    features_path = root / "features.json"
    if features_path.exists():
        feature_names = json.loads(features_path.read_text(encoding="utf-8"))
    else:
        feature_names = [f"f_{j:05d}" for j in range(X_csr.shape[1])]

    return (
        np.array(ids, dtype=str),
        np.array(months, dtype=str),
        np.array(labels, dtype=int),
        X_csr,
        feature_names,
    )


def fit_train_only_scaler(X_train):
    """Compute train-only standard deviation scale (CSR-safe, no future leakage)."""
    if sparse.issparse(X_train):
        mean = np.asarray(X_train.mean(axis=0)).ravel()
        var = np.asarray(X_train.multiply(X_train).mean(axis=0)).ravel() - mean**2
        center = np.zeros(X_train.shape[1], dtype=np.float64)
    else:
        center = np.asarray(X_train.mean(axis=0), dtype=np.float64)
        var = np.asarray(X_train.var(axis=0), dtype=np.float64)
    scale = np.sqrt(np.maximum(var, 0.0))
    scale[scale < 0.1] = 1.0
    return center, scale


def apply_scaler(X, center, scale):
    """Apply train-only scaling while preserving sparsity for CSR matrices."""
    if sparse.issparse(X):
        return X.multiply(1.0 / scale).tocsr().astype(np.float32)
    return ((X - center) / scale).astype(np.float32)
