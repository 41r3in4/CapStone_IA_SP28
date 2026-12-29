"""
Monthly classification metrics and Area Under Time (AUT) module — IA27SP-08 (Proposal 12/2026).

References:
- Section 6.3, Table 4 (Split-point bias control [15]): Rolling 12-month AUT (mean and std).
- Section 6.7, Eq. (5) (TESSERACT [3]): Monthly F1, FNR, FPR on the malware class and trapezoidal AUT(f, N).
- Table 10 (Preparation phase — Thinh, Huyen): AUT module.

Preserves `measure(y, predicted)` for minimal environments (e.g., Docker baseline runner) without pandas.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from driftlab.metrics import metrics as _driftlab_metrics, ratio as _driftlab_ratio

try:
    import pandas as pd
except ImportError:  # pragma: no cover - allows minimal baseline env to import measure()
    pd = None  # type: ignore[assignment]


def measure(y, predicted):
    """Wrapper over `driftlab.metrics.metrics` adding malware-class precision and recall."""
    result = _driftlab_metrics(y, predicted)
    tp = result["tp"]
    result["precision"] = _driftlab_ratio(tp, tp + result["fp"])
    result["recall"] = _driftlab_ratio(tp, tp + result["fn"])
    return result


def compute_binary_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """
    Compute binary malware-class metrics (Positive = 1) for a single evaluation window.

    Metrics: TP, FP, TN, FN, F1, FNR, FPR, Precision, Recall, malware_ratio,
    and optional ROC-AUC / PR-AUC when `y_score` is provided with both classes present.
    """
    for vector in (y_true,y_pred):
        if np.ndim(vector) != 1 or not np.isin(vector,[0,1]).all():
            raise ValueError("Expected one-dimensional binary labels")
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}.")
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on an empty sample set.")

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))

    n_total = len(yt)
    n_malware = tp + fn
    n_benign = tn + fp

    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fnr = fn / n_malware if n_malware > 0 else 0.0
    fpr = fp / n_benign if n_benign > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / n_malware if n_malware > 0 else 0.0

    roc_auc = np.nan
    pr_auc = np.nan
    if y_score is not None and n_malware > 0 and n_benign > 0:
        scores = np.asarray(y_score, dtype=float)
        if not np.isnan(scores).any():
            roc_auc = float(roc_auc_score(yt, scores))
            pr_auc = float(average_precision_score(yt, scores))

    return {
        "n_samples": int(n_total),
        "n_malware": int(n_malware),
        "n_benign": int(n_benign),
        "malware_ratio": float(n_malware / n_total),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "f1": float(f1),
        "fnr": float(fnr),
        "fpr": float(fpr),
        "precision": float(precision),
        "recall": float(recall),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def compute_aut(
    metric_series: Sequence[float],
    window_n: Optional[int] = None,
) -> float:
    """
    Compute Area Under Time (AUT) using the TESSERACT trapezoidal rule (Proposal 12/2026, Eq. 5):
        AUT(f, N) = [1 / (N - 1)] * sum_{k=1}^{N-1} (f(k) + f(k + 1)) / 2

    Parameters
    ----------
    metric_series : sequence of float
        Chronologically ordered monthly metric values.
    window_n : int, optional
        If provided, compute AUT over the first `window_n` months.
    """
    values = np.asarray(metric_series, dtype=float)
    if np.isnan(values).any():
        raise ValueError("Metric series contains NaN; cannot compute AUT.")

    if window_n is not None:
        if window_n < 2:
            raise ValueError(f"window_n must be >= 2, got {window_n}.")
        if len(values) < window_n:
            raise ValueError(f"Series has only {len(values)} months, fewer than window_n={window_n}.")
        values = values[:window_n]

    n = len(values)
    if n < 2:
        raise ValueError(f"At least 2 monthly points are required for AUT, got {n}.")

    trapezoids = 0.5 * (values[:-1] + values[1:])
    return float(np.sum(trapezoids) / (n - 1))


def compute_rolling_12m_aut(
    metric_series: Sequence[float],
    months: Optional[Sequence[str]] = None,
    window_months: int = 12,
    step: int = 1,
) -> Dict[str, object]:
    """
    Compute AUT over every `window_months`-month window (default 12 months) along with
    mean and sample std to control split-point bias (Proposal 12/2026, Section 6.3, Table 4).
    """
    values = np.asarray(metric_series, dtype=float)
    if np.isnan(values).any():
        raise ValueError("Metric series contains NaN; cannot compute rolling AUT.")
    if window_months < 2:
        raise ValueError(f"window_months must be >= 2, got {window_months}.")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}.")
    if len(values) < window_months:
        raise ValueError(
            f"Series has only {len(values)} months, fewer than window_months={window_months}."
        )
    if months is not None and len(months) != len(values):
        raise ValueError("Length of `months` must match `metric_series`.")

    window_records: List[Dict[str, object]] = []
    aut_vals: List[float] = []
    for start in range(0, len(values) - window_months + 1, step):
        end = start + window_months
        val = compute_aut(values[start:end])
        aut_vals.append(val)
        window_records.append(
            {
                "window_id": len(window_records) + 1,
                "start_idx": start + 1,
                "end_idx": end,
                "start_month": str(months[start]) if months is not None else str(start + 1),
                "end_month": str(months[end - 1]) if months is not None else str(end),
                "aut": float(val),
            }
        )

    arr = np.asarray(aut_vals, dtype=float)
    return {
        "window_months": int(window_months),
        "step": int(step),
        "n_windows": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "windows": window_records,
    }


def evaluate_monthly_predictions(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sample-level predictions into chronological monthly metrics per configuration."""
    from .schema import validate_prediction_dataframe

    df = validate_prediction_dataframe(predictions_df)
    group_cols = ["dataset", "model", "method", "split_type", "seed", "month_idx", "month"]
    if "feature_set" in df.columns:
        group_cols.insert(1, "feature_set")

    has_score = "y_score" in df.columns
    has_queried = "is_queried" in df.columns
    has_train_time = "train_time_sec" in df.columns
    has_infer_time = "infer_time_ms" in df.columns
    has_memory = "memory_mb" in df.columns

    records: List[Dict[str, object]] = []
    for keys, grp in df.groupby(group_cols, sort=True):
        meta = dict(zip(group_cols, keys))
        y_score = grp["y_score"].to_numpy() if has_score and not grp["y_score"].isna().all() else None
        row: Dict[str, object] = {
            **meta,
            **compute_binary_classification_metrics(
                y_true=grp["y_true"].to_numpy(),
                y_pred=grp["y_pred"].to_numpy(),
                y_score=y_score,
            ),
        }
        if has_queried:
            row["num_labeled"] = int(grp["is_queried"].fillna(0).sum())
            row["labeled_ratio"] = float(row["num_labeled"] / len(grp))
        if has_train_time and grp["train_time_sec"].notna().any():
            row["train_time_sec"] = float(grp["train_time_sec"].dropna().iloc[0])
        if has_infer_time and grp["infer_time_ms"].notna().any():
            row["infer_latency_ms"] = float(grp["infer_time_ms"].mean())
        if has_memory and grp["memory_mb"].notna().any():
            row["memory_mb"] = float(grp["memory_mb"].max())
        records.append(row)

    return pd.DataFrame(records).sort_values(group_cols).reset_index(drop=True)


def compute_aut_table_per_seed(
    monthly_df: pd.DataFrame,
    metrics: Sequence[str] = ("f1", "fnr", "fpr"),
    horizons: Sequence[Optional[int]] = (12, 24, None),
) -> pd.DataFrame:
    """Compute per-seed AUT over specified horizons (e.g., 12m, 24m, full test span) for temporal runs."""
    temporal_df = monthly_df[monthly_df["split_type"] == "temporal"].copy()
    if temporal_df.empty:
        raise ValueError("No temporal evaluation rows found (split_type == 'temporal').")

    group_cols = ["dataset", "model", "method", "seed"]
    if "feature_set" in temporal_df.columns:
        group_cols.insert(1, "feature_set")

    rows: List[Dict[str, object]] = []
    for keys, grp in temporal_df.groupby(group_cols, sort=True):
        grp_sorted = grp.sort_values("month_idx")
        n_available = len(grp_sorted)
        meta = dict(zip(group_cols, keys))

        for h in horizons:
            effective_n = n_available if h is None else h
            horizon_label = f"full_{n_available}m" if h is None else f"{h}m"
            if n_available < effective_n or effective_n < 2:
                continue
            row: Dict[str, object] = {
                **meta,
                "horizon_label": horizon_label,
                "window_months": int(effective_n),
            }
            for metric_name in metrics:
                if metric_name in grp_sorted.columns:
                    row[f"aut_{metric_name}"] = compute_aut(
                        grp_sorted[metric_name].to_numpy(dtype=float),
                        window_n=effective_n,
                    )
            rows.append(row)

    return pd.DataFrame(rows)


def compute_rolling_12m_aut_table(
    monthly_df: pd.DataFrame,
    metrics: Sequence[str] = ("f1", "fnr", "fpr"),
    window_months: int = 12,
    step: int = 1,
) -> pd.DataFrame:
    """Summarize rolling 12-month AUT (mean, std, min, max) per temporal configuration (Proposal Table 4)."""
    temporal_df = monthly_df[monthly_df["split_type"] == "temporal"].copy()
    if temporal_df.empty:
        raise ValueError("No temporal evaluation rows found (split_type == 'temporal').")

    group_cols = ["dataset", "model", "method", "seed"]
    if "feature_set" in temporal_df.columns:
        group_cols.insert(1, "feature_set")

    rows: List[Dict[str, object]] = []
    for keys, grp in temporal_df.groupby(group_cols, sort=True):
        grp_sorted = grp.sort_values("month_idx")
        if len(grp_sorted) < window_months:
            continue
        meta = dict(zip(group_cols, keys))
        months = grp_sorted["month"].astype(str).tolist()
        row: Dict[str, object] = {
            **meta,
            "window_months": int(window_months),
            "step": int(step),
            "n_total_months": int(len(grp_sorted)),
        }
        for metric_name in metrics:
            if metric_name in grp_sorted.columns:
                res = compute_rolling_12m_aut(
                    grp_sorted[metric_name].to_numpy(dtype=float),
                    months=months,
                    window_months=window_months,
                    step=step,
                )
                row["n_windows"] = res["n_windows"]
                row[f"aut_{window_months}m_{metric_name}_mean"] = res["mean"]
                row[f"aut_{window_months}m_{metric_name}_std"] = res["std"]
                row[f"aut_{window_months}m_{metric_name}_min"] = res["min"]
                row[f"aut_{window_months}m_{metric_name}_max"] = res["max"]
        rows.append(row)

    return pd.DataFrame(rows)
