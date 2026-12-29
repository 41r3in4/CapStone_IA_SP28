"""
Data schema for the AUT and TESSERACT C1-C3 evaluation modules — IA27SP-08 (Proposal 12/2026).

References:
- Section 6.2-6.3 (Tables 3 & 4): Dataset splits, C1-C3 constraints, deduplication, and 12m rolling AUT.
- Section 6.7 (Eq. 5): Monthly F1, FNR, FPR and Area Under Time (AUT).
- Table 10 (Preparation phase — Thinh, Huyen): AUT module and C1-C3 leakage verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence
import numpy as np
import pandas as pd


REQUIRED_PREDICTION_COLUMNS: List[str] = [
    "dataset",      # e.g., D1_APIGraph, D2_AndroZoo, D3_LAMDA
    "model",        # e.g., HiCon (Chen et al.), Drebin-SVM
    "method",       # e.g., Random_Split, B0, B1_6Months, C1, C2, C3, C4, C3_locked
    "split_type",   # "random" or "temporal"
    "seed",         # Random seed (e.g., 42)
    "month",        # "YYYY-MM" for temporal windows, or "RANDOM" for random split
    "month_idx",    # 1..N for temporal windows, 0 for random split
    "sample_id",    # Unique sample identifier
    "y_true",       # Binary ground truth: 0 = benign, 1 = malware
    "y_pred",       # Binary prediction: 0 = benign, 1 = malware
]

OPTIONAL_PREDICTION_COLUMNS: List[str] = [
    "feature_set",  # Optional feature label (e.g., Drebin)
    "y_score",      # Malware score/probability for ROC-AUC and PR-AUC
    "timestamp",    # Sample timestamp for C1-C2 checks
    "family",       # Malware family label
    "budget_pct",   # Labeling budget (0.01 or 0.05)
    "is_queried",   # 1 if queried for label in month t, else 0
    "train_time_sec",
    "infer_time_ms",
    "memory_mb",
]


@dataclass
class DeduplicationReport:
    """Summary of earliest-occurrence feature vector deduplication (Proposal 12/2026, Table 4)."""
    n_before: int
    n_after: int
    n_removed: int
    removed_ratio: float
    conflicting_label_groups: int
    malware_ratio_before: float
    malware_ratio_after: float
    kept_indices: np.ndarray


@dataclass
class ValidationReport:
    """Result of TESSERACT C1-C3 and data-isolation leakage checks (Proposal 12/2026, Table 4 & Fig. 1)."""
    passed: bool
    c1_temporal_order_ok: bool
    c2_window_consistency_ok: bool
    c3_malware_ratio_ok: bool
    no_duplicate_ids_ok: bool
    no_duplicate_features_ok: bool
    no_validation_leakage_ok: bool = True
    no_calibration_leakage_ok: bool = True
    no_monitoring_leakage_ok: bool = True
    messages: List[str] = field(default_factory=list)
    monthly_stats: Optional[pd.DataFrame] = None


def validate_prediction_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a sample-level prediction log DataFrame."""
    if df is None or df.empty:
        raise ValueError("Input prediction DataFrame is empty.")

    missing_cols = [c for c in REQUIRED_PREDICTION_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. Required: {REQUIRED_PREDICTION_COLUMNS}"
        )

    out = df.copy()
    critical_cols = ["dataset", "model", "method", "split_type", "seed", "month_idx", "y_true", "y_pred"]
    for col in critical_cols + ["sample_id", "month"]:
        if out[col].isna().any():
            raise ValueError(f"Column '{col}' contains {int(out[col].isna().sum())} missing values.")

    for col in ("y_true","y_pred","month_idx","seed"):
        values = pd.to_numeric(out[col],errors="raise")
        if not np.isfinite(values).all() or not (values % 1 == 0).all():
            raise ValueError(f"Expected integers in {col}")
    if out["sample_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty sample_id")
    identity = ["dataset","model","method","split_type","seed","sample_id"]
    if "feature_set" in out:
        identity.append("feature_set")
    if out.duplicated(identity).any():
        raise ValueError("Repeated prediction for a sample")
    out["y_true"] = out["y_true"].astype(int)
    out["y_pred"] = out["y_pred"].astype(int)
    out["seed"] = out["seed"].astype(int)
    out["month_idx"] = out["month_idx"].astype(int)

    invalid_true = set(out["y_true"].unique()) - {0, 1}
    invalid_pred = set(out["y_pred"].unique()) - {0, 1}
    if invalid_true:
        raise ValueError(f"y_true must be binary {{0, 1}}, found: {invalid_true}")
    if invalid_pred:
        raise ValueError(f"y_pred must be binary {{0, 1}}, found: {invalid_pred}")

    out["split_type"] = out["split_type"].astype(str).str.lower().str.strip()
    invalid_splits = set(out["split_type"].unique()) - {"random", "temporal"}
    if invalid_splits:
        raise ValueError(f"split_type must be 'random' or 'temporal', found: {invalid_splits}")

    if "y_score" in out.columns:
        out["y_score"] = pd.to_numeric(out["y_score"], errors="coerce")

    return out


def validate_required_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Raise ValueError if any required column is missing from `df`."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
