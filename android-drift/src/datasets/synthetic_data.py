"""Generate and load synthetic monthly binary Android-like feature data with concept drift."""
import csv
from pathlib import Path
import numpy as np
from scipy import sparse

from src.config import ROOT


def generate_synthetic_csv(
    output_path=None,
    n_months=20,
    samples_per_month=200,
    n_features=32,
    malware_rate=0.10,
    seed=42,
):
    """Create a synthetic dataset: 12 initial months + 8 drifting future months."""
    rng = np.random.default_rng(seed)
    fieldnames = ["sample_id", "month", "label"] + [f"f_{j:03d}" for j in range(n_features)]
    if output_path is None:
        output_path = ROOT / "data" / "processed" / f"synthetic_demo_s{seed}.csv"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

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

            p_ben = np.full(n_features, 0.12)
            p_ben[:8] = 0.25

            drift = max(0.0, (t - 11) / max(1, n_months - 12))
            p_mal = np.full(n_features, 0.12)
            p_mal[8:16] = 0.78 - 0.55 * drift
            p_mal[16:24] = 0.15 + 0.65 * drift

            X = np.zeros((samples_per_month, n_features), dtype=int)
            ben_mask = y == 0
            mal_mask = y == 1
            X[ben_mask] = (rng.random((ben_mask.sum(), n_features)) < p_ben).astype(int)
            X[mal_mask] = (rng.random((mal_mask.sum(), n_features)) < p_mal).astype(int)

            for i in range(samples_per_month):
                rec = {
                    "sample_id": f"syn_{month_str}_{i:04d}",
                    "month": month_str,
                    "label": int(y[i]),
                }
                for j in range(n_features):
                    rec[f"f_{j:03d}"] = int(X[i, j])
                writer.writerow(rec)
    return out


def load_synthetic_csv(csv_path):
    """Load CSV into sample_ids, months, labels, feature matrix X, and feature names."""
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        feature_cols = [c for c in (reader.fieldnames or []) if c.startswith("f_")]
        if not feature_cols:
            raise ValueError("No feature columns starting with 'f_' found")
        ids, months, labels, rows = [], [], [], []
        for row in reader:
            ids.append(row["sample_id"])
            months.append(row["month"])
            labels.append(int(row["label"]))
            rows.append([float(row[c]) for c in feature_cols])
    return (
        np.array(ids, dtype=str),
        np.array(months, dtype=str),
        np.array(labels, dtype=int),
        np.array(rows, dtype=np.float64),
        feature_cols,
    )


def fit_train_only_scaler(X_train):
    """Compute train-only standard deviation scale (CSR-safe, no future leakage)."""
    if sparse.issparse(X_train):
        mean = np.asarray(X_train.mean(axis=0)).ravel()
        var = np.asarray(X_train.multiply(X_train).mean(axis=0)).ravel() - mean**2
        center = np.zeros(X_train.shape[1], dtype=np.float64)
    else:
        center = X_train.mean(axis=0)
        var = X_train.var(axis=0)
    scale = np.sqrt(np.maximum(var, 0.0))
    scale[scale < 0.1] = 1.0
    return center, scale


def apply_scaler(X, center, scale):
    if sparse.issparse(X):
        return X.multiply(1.0 / scale).tocsr()
    return (X - center) / scale
