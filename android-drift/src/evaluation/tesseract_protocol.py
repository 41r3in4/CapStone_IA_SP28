"""
TESSERACT C1-C3 constraint validation and data-leakage prevention — IA27SP-08 (Proposal 12/2026).

References:
- Pendlebury et al., USENIX Security 2019 [3] & Kan et al. Extended 2024 [4]
- Molina-Coronado et al., Computers & Security 2023 [7]
- Chow et al., IEEE SaTML 2026 (Beyond the Tesseract) [15]
- Proposal 12/2026: Section 6.2-6.3 (Tables 3 & 4), Figure 1, Section 6.4 (C=20%), Section 6.7 (V=10%/month),
  and Table 10 (Preparation phase — Thinh, Huyen: AUT module and C1-C3 verification).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .schema import DeduplicationReport, ValidationReport


class TesseractViolationError(AssertionError):
    """Fail-fast exception raised immediately when C1-C3 or data isolation is violated."""


@dataclass
class TemporalSplitResult:
    """Temporal split outputs following Proposal 12/2026 Table 3 and Figure 1."""
    train_indices: np.ndarray
    calibration_indices: np.ndarray
    test_windows: List[Tuple[int, str, np.ndarray]]  # (month_idx 1..N, "YYYY-MM", indices)
    train_months: List[str]
    test_months: List[str]
    validation_windows: List[Tuple[int, str, np.ndarray]] = field(default_factory=list)
    validation_months: List[str] = field(default_factory=list)
    monitoring_windows: List[Tuple[int, str, np.ndarray]] = field(default_factory=list)


def _hash_feature_rows(X: np.ndarray) -> List[str]:
    """Compute SHA-256 hashes per feature vector row (supports dense arrays and scipy sparse matrices)."""
    hashes: List[str] = []
    if hasattr(X, "tocsr"):
        csr = X.tocsr()
        for i in range(csr.shape[0]):
            start, end = csr.indptr[i], csr.indptr[i + 1]
            row_bytes = csr.indices[start:end].tobytes() + csr.data[start:end].tobytes()
            hashes.append(hashlib.sha256(row_bytes).hexdigest())
    else:
        arr = np.ascontiguousarray(X)
        for i in range(arr.shape[0]):
            hashes.append(hashlib.sha256(arr[i].tobytes()).hexdigest())
    return hashes


def deduplicate_feature_vectors(
    metadata_df: pd.DataFrame,
    X: np.ndarray,
    timestamp_col: str = "timestamp",
    label_col: str = "y_true",
) -> DeduplicationReport:
    """
    Deduplicate identical feature vectors by keeping the earliest chronological occurrence
    and reporting the removed ratio and label-conflict count (Proposal 12/2026, Table 4).
    """
    if len(metadata_df) != X.shape[0]:
        raise ValueError(
            f"Metadata row count ({len(metadata_df)}) does not match feature matrix rows ({X.shape[0]})."
        )
    if len(metadata_df) == 0:
        return DeduplicationReport(
            n_before=0,
            n_after=0,
            n_removed=0,
            removed_ratio=0.0,
            conflicting_label_groups=0,
            malware_ratio_before=0.0,
            malware_ratio_after=0.0,
            kept_indices=np.array([], dtype=int),
        )

    order = np.argsort(
        pd.to_datetime(metadata_df[timestamp_col]).to_numpy(), kind="mergesort"
    )
    labels = metadata_df[label_col].astype(int).to_numpy()
    hashes = _hash_feature_rows(X)

    first_seen_label: Dict[str, int] = {}
    conflict_hashes: set[str] = set()
    kept_positions: List[int] = []

    for pos in order:
        h = hashes[int(pos)]
        lbl = int(labels[int(pos)])
        if h not in first_seen_label:
            first_seen_label[h] = lbl
            kept_positions.append(int(pos))
        elif first_seen_label[h] != lbl:
            conflict_hashes.add(h)

    kept_arr = np.sort(np.asarray(kept_positions, dtype=int))
    n_before = len(metadata_df)
    n_after = len(kept_arr)
    n_removed = n_before - n_after
    return DeduplicationReport(
        n_before=n_before,
        n_after=n_after,
        n_removed=n_removed,
        removed_ratio=float(n_removed / n_before) if n_before > 0 else 0.0,
        conflicting_label_groups=len(conflict_hashes),
        malware_ratio_before=float(np.mean(labels == 1)),
        malware_ratio_after=float(np.mean(labels[kept_arr] == 1)) if n_after > 0 else 0.0,
        kept_indices=kept_arr,
    )


def validate_tesseract_constraints(
    train_df: pd.DataFrame,
    test_windows: List[Tuple[int, str, pd.DataFrame]],
    timestamp_col: str = "timestamp",
    id_col: str = "sample_id",
    label_col: str = "y_true",
    target_malware_ratio: Optional[float] = 0.10,
    ratio_tolerance: float = 0.05,
    X_train: Optional[np.ndarray] = None,
    X_test_windows: Optional[List[np.ndarray]] = None,
    calibration_df: Optional[pd.DataFrame] = None,
    validation_windows: Optional[List[Tuple[int, str, pd.DataFrame]]] = None,
    monitoring_windows: Optional[List[Tuple[int, str, pd.DataFrame]]] = None,
    fail_fast: bool = False,
) -> ValidationReport:
    """
    Validate TESSERACT C1-C3 constraints, ID/feature non-overlap, and isolation of
    calibration (C), 6-month validation, and monitoring (V) sets (Proposal 12/2026, Table 4).
    """
    messages: List[str] = []

    if train_df.empty or not test_windows:
        report = ValidationReport(
            passed=False,
            c1_temporal_order_ok=False,
            c2_window_consistency_ok=False,
            c3_malware_ratio_ok=False,
            no_duplicate_ids_ok=False,
            no_duplicate_features_ok=False,
            messages=["Training set or test windows list is empty."],
        )
        if fail_fast:
            raise TesseractViolationError(report.messages[0])
        return report

    frames = [train_df] + [w[2] for windows in
              (test_windows, validation_windows or [], monitoring_windows or []) for w in windows]
    if calibration_df is not None:
        frames.append(calibration_df)
    for frame in frames:
        if frame.empty or frame[[timestamp_col,id_col,label_col]].isna().any().any():
            raise TesseractViolationError("Empty partition or missing timestamp, ID or class")
        if not frame[label_col].isin([0,1]).all():
            raise TesseractViolationError("Expected binary labels")
    train_ts = pd.to_datetime(train_df[timestamp_col])
    max_train_ts = train_ts.max()
    prev_window_max_ts = max_train_ts

    c1_ok = True
    c2_ok = True
    c3_ok = True
    no_dup_ids_ok = True
    train_ids = set(train_df[id_col].astype(str))
    if any(frame[id_col].astype(str).duplicated().any() for frame in frames):
        no_dup_ids_ok = False
        messages.append("[DUPLICATE FAIL] Repeated IDs within a partition.")
    seen_test_ids: set[str] = set()
    monthly_rows: List[Dict[str, object]] = []

    for month_idx, month_label, w_df in test_windows:
        if w_df.empty:
            c2_ok = False
            messages.append(f"[C2 FAIL] Test window {month_idx} ({month_label}) is empty.")
            continue

        w_ts = pd.to_datetime(w_df[timestamp_col])
        min_w_ts, max_w_ts = w_ts.min(), w_ts.max()

        # C1: Strictly chronological train -> test and non-overlapping test windows
        if min_w_ts <= max_train_ts:
            c1_ok = False
            messages.append(
                f"[C1 FAIL] Temporal leakage in {month_label}: "
                f"min(test_ts)={min_w_ts.date()} <= max(train_ts)={max_train_ts.date()}."
            )
        if min_w_ts < prev_window_max_ts and month_idx > 1:
            c1_ok = False
            messages.append(
                f"[C1 FAIL] Chronological overlap between window {month_idx - 1} and {month_idx} ({month_label})."
            )
        prev_window_max_ts = max(prev_window_max_ts, max_w_ts)

        # C2: Every sample in the window must belong to the same calendar month
        ym_values = w_ts.dt.to_period("M").astype(str).unique().tolist()
        if len(ym_values) != 1 or ym_values[0] != month_label:
            c2_ok = False
            messages.append(
                f"[C2 FAIL] Window {month_label} contains inconsistent months: {ym_values}."
            )

        # C3: Realistic malware ratio (~10% +/- tolerance)
        n_total = len(w_df)
        n_mal = int((w_df[label_col].astype(int) == 1).sum())
        n_ben = n_total - n_mal
        mal_ratio = n_mal / n_total
        within_c3 = target_malware_ratio is None or abs(mal_ratio - target_malware_ratio) <= ratio_tolerance
        if not within_c3:
            c3_ok = False
            messages.append(
                f"[C3 FAIL] Month {month_label}: malware ratio={mal_ratio:.3f} "
                f"outside {target_malware_ratio:.2f} +/- {ratio_tolerance:.2f}."
            )

        # Duplicate sample ID checks
        w_ids = set(w_df[id_col].astype(str))
        overlap_train = train_ids.intersection(w_ids)
        overlap_prev = seen_test_ids.intersection(w_ids)
        if overlap_train:
            no_dup_ids_ok = False
            messages.append(f"[LEAKAGE FAIL] Month {month_label} shares {len(overlap_train)} IDs with train.")
        if overlap_prev:
            no_dup_ids_ok = False
            messages.append(f"[DUPLICATE FAIL] Month {month_label} shares {len(overlap_prev)} IDs with prior test months.")
        seen_test_ids.update(w_ids)

        monthly_rows.append(
            {
                "month_idx": month_idx,
                "month": month_label,
                "n_samples": n_total,
                "n_malware": n_mal,
                "n_benign": n_ben,
                "malware_ratio": mal_ratio,
                "c3_within_tolerance": within_c3,
                "min_timestamp": min_w_ts,
                "max_timestamp": max_w_ts,
            }
        )

    # Feature vector leakage checks (dense or sparse CSR)
    no_dup_feat_ok = True
    if (X_train is None) != (X_test_windows is None):
        raise ValueError("Provide train and test features together")
    if X_train is not None and X_test_windows is not None:
        if len(X_test_windows) != len(test_windows) or X_train.shape[0] != len(train_df):
            raise ValueError("Features do not match partition sizes")
        train_hashes = set(_hash_feature_rows(X_train))
        if len(train_hashes) != len(train_df):
            no_dup_feat_ok = False
            messages.append("[FEATURE LEAKAGE FAIL] Duplicate training vectors")
        for (_, month_label, frame), X_w in zip(test_windows, X_test_windows):
            if X_w.shape != (len(frame), X_train.shape[1]):
                raise ValueError("Feature shape mismatch")
            hashes = set(_hash_feature_rows(X_w))
            if len(hashes) != len(frame):
                no_dup_feat_ok = False
                messages.append(f"[FEATURE LEAKAGE FAIL] Duplicate vectors in {month_label}")
            overlap_feat = train_hashes.intersection(hashes)
            train_hashes.update(hashes)
            if overlap_feat:
                no_dup_feat_ok = False
                messages.append(
                    f"[FEATURE LEAKAGE FAIL] Month {month_label} shares {len(overlap_feat)} identical feature vectors with earlier partitions."
                )

    # Calibration set C isolation check (Proposal Section 6.4)
    no_cal_leak_ok = True
    cal_ids: set[str] = set()
    if calibration_df is not None and not calibration_df.empty:
        cal_ids = set(calibration_df[id_col].astype(str))
        cal_ts = pd.to_datetime(calibration_df[timestamp_col])
        if cal_ids.intersection(train_ids):
            no_cal_leak_ok = False
            messages.append(f"[CALIBRATION LEAKAGE FAIL] C shares {len(cal_ids.intersection(train_ids))} IDs with train.")
        if cal_ids.intersection(seen_test_ids):
            no_cal_leak_ok = False
            messages.append(f"[CALIBRATION LEAKAGE FAIL] C shares {len(cal_ids.intersection(seen_test_ids))} IDs with test.")
        first_test_min = min(pd.to_datetime(w[2][timestamp_col]).min() for w in test_windows if not w[2].empty)
        if cal_ts.max() >= first_test_min:
            no_cal_leak_ok = False
            messages.append("[CALIBRATION LEAKAGE FAIL] Calibration set C is not strictly before test windows.")

    # Validation window isolation check (Proposal Table 3: 6 separate validation months)
    no_val_leak_ok = True
    val_ids: set[str] = set()
    if validation_windows:
        previous = max_train_ts if not cal_ids else max(max_train_ts, cal_ts.max())
        for _, v_lbl, v_df in validation_windows:
            if v_df.empty:
                continue
            v_ts = pd.to_datetime(v_df[timestamp_col])
            if v_ts.min() <= previous or not v_ts.dt.strftime("%Y-%m").eq(v_lbl).all():
                no_val_leak_ok = False
                messages.append(f"[VALIDATION LEAKAGE FAIL] Validation month {v_lbl} is not strictly after train.")
            previous = v_ts.max()
            v_set = set(v_df[id_col].astype(str))
            if v_set & (cal_ids | val_ids):
                no_val_leak_ok = False
                messages.append(f"[VALIDATION LEAKAGE FAIL] {v_lbl} repeats calibration or validation IDs")
            if v_set.intersection(train_ids) or v_set.intersection(seen_test_ids):
                no_val_leak_ok = False
                messages.append(f"[VALIDATION LEAKAGE FAIL] Validation month {v_lbl} overlaps with train or test.")
            val_ids.update(v_set)
        if any(not w[2].empty for w in validation_windows):
            max_val_ts = max(pd.to_datetime(w[2][timestamp_col]).max() for w in validation_windows if not w[2].empty)
            first_test_min = min(pd.to_datetime(w[2][timestamp_col]).min() for w in test_windows if not w[2].empty)
            if first_test_min <= max_val_ts:
                no_val_leak_ok = False
                messages.append("[VALIDATION LEAKAGE FAIL] Test windows are not strictly after validation months.")

    # Monitoring set V isolation check (Proposal Section 6.7: 10%/month strictly held out)
    no_mon_leak_ok = True
    if monitoring_windows:
        mon_ids: set[str] = set()
        for _, m_lbl, m_df in monitoring_windows:
            if m_df.empty:
                continue
            if m_lbl not in {w[1] for w in test_windows} or not pd.to_datetime(
                    m_df[timestamp_col]).dt.strftime("%Y-%m").eq(m_lbl).all():
                no_mon_leak_ok = False
                messages.append(f"[MONITORING LEAKAGE FAIL] Invalid monitoring month {m_lbl}")
            m_set = set(m_df[id_col].astype(str))
            if m_set.intersection(mon_ids):
                no_mon_leak_ok = False
                messages.append(f"[MONITORING LEAKAGE FAIL] Monitoring set V repeats IDs in {m_lbl}.")
            mon_ids.update(m_set)
        for role_name, role_ids in (
            ("train", train_ids),
            ("calibration", cal_ids),
            ("validation", val_ids),
            ("test_stream", seen_test_ids),
        ):
            overlap = mon_ids.intersection(role_ids)
            if overlap:
                no_mon_leak_ok = False
                messages.append(
                    f"[MONITORING LEAKAGE FAIL] Monitoring set V overlaps {len(overlap)} IDs with '{role_name}'."
                )

    passed = (
        c1_ok
        and c2_ok
        and c3_ok
        and no_dup_ids_ok
        and no_dup_feat_ok
        and no_cal_leak_ok
        and no_val_leak_ok
        and no_mon_leak_ok
    )
    if passed:
        messages.append(
            f"[PASS] All TESSERACT C1-C3 and leakage-isolation checks passed across {len(test_windows)} monthly windows."
        )

    report = ValidationReport(
        passed=passed,
        c1_temporal_order_ok=c1_ok,
        c2_window_consistency_ok=c2_ok,
        c3_malware_ratio_ok=c3_ok,
        no_duplicate_ids_ok=no_dup_ids_ok,
        no_duplicate_features_ok=no_dup_feat_ok,
        no_validation_leakage_ok=no_val_leak_ok,
        no_calibration_leakage_ok=no_cal_leak_ok,
        no_monitoring_leakage_ok=no_mon_leak_ok,
        messages=messages,
        monthly_stats=pd.DataFrame(monthly_rows),
    )
    if fail_fast and not report.passed:
        raise TesseractViolationError(" | ".join(report.messages))
    return report


def assert_monthly_tesseract_step(
    train_max_timestamp,
    month_label: str,
    window_df: pd.DataFrame,
    seen_ids: Iterable[str],
    monitoring_ids: Optional[Iterable[str]] = None,
    timestamp_col: str = "timestamp",
    id_col: str = "sample_id",
    label_col: str = "y_true",
    target_malware_ratio: float = 0.10,
    ratio_tolerance: float = 0.05,
    enforce_c3: bool = True,
) -> Dict[str, object]:
    """
    Fail-fast per-month guard inside the monthly simulation loop (Proposal 12/2026, Table 4):
    raises `TesseractViolationError` immediately if C1, C2, C3, or monitoring isolation is violated.
    """
    if window_df.empty:
        raise TesseractViolationError(f"[C2 FAIL] Monthly window {month_label} is empty.")

    train_max_ts = pd.to_datetime(train_max_timestamp)
    w_ts = pd.to_datetime(window_df[timestamp_col])
    min_w_ts, max_w_ts = w_ts.min(), w_ts.max()

    if min_w_ts <= train_max_ts:
        raise TesseractViolationError(
            f"[C1 FAIL] Month {month_label}: min(test_ts)={min_w_ts.date()} <= max(train_ts)={train_max_ts.date()}."
        )

    ym_values = w_ts.dt.to_period("M").astype(str).unique().tolist()
    if len(ym_values) != 1 or ym_values[0] != month_label:
        raise TesseractViolationError(
            f"[C2 FAIL] Month {month_label} contains inconsistent calendar months: {ym_values}."
        )

    n_total = len(window_df)
    n_mal = int((window_df[label_col].astype(int) == 1).sum())
    mal_ratio = n_mal / n_total
    if enforce_c3 and abs(mal_ratio - target_malware_ratio) > ratio_tolerance:
        raise TesseractViolationError(
            f"[C3 FAIL] Month {month_label}: malware ratio={mal_ratio:.3f} "
            f"outside {target_malware_ratio:.2f} +/- {ratio_tolerance:.2f}."
        )

    w_ids = set(window_df[id_col].astype(str))
    overlap_seen = w_ids.intersection(set(map(str, seen_ids)))
    if overlap_seen:
        raise TesseractViolationError(
            f"[LEAKAGE FAIL] Month {month_label} shares {len(overlap_seen)} IDs with prior windows/train."
        )
    if monitoring_ids is not None:
        overlap_mon = w_ids.intersection(set(map(str, monitoring_ids)))
        if overlap_mon:
            raise TesseractViolationError(
                f"[MONITORING LEAKAGE FAIL] Month {month_label} contains {len(overlap_mon)} samples from monitoring set V."
            )

    return {
        "month": month_label,
        "n_samples": n_total,
        "n_malware": n_mal,
        "malware_ratio": mal_ratio,
        "min_timestamp": min_w_ts,
        "max_timestamp": max_w_ts,
    }


def validate_monitoring_isolation(
    monitoring_ids: Iterable[str],
    used_ids_by_role: Dict[str, Iterable[str]],
    fail_fast: bool = True,
) -> Tuple[bool, List[str]]:
    """
    Verify that monitoring set V (10%/month, Proposal Section 6.7) is never used for
    training, calibration, label querying, or replay memory.
    """
    mon_set = set(map(str, monitoring_ids))
    violations: List[str] = []
    for role, ids in used_ids_by_role.items():
        overlap = mon_set.intersection(set(map(str, ids)))
        if overlap:
            violations.append(
                f"[MONITORING LEAKAGE FAIL] Monitoring set V leaked {len(overlap)} samples into '{role}'."
            )
    if violations and fail_fast:
        raise TesseractViolationError(" | ".join(violations))
    return (len(violations) == 0), violations


def create_temporal_splits(
    metadata_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    id_col: str = "sample_id",
    label_col: str = "y_true",
    initial_train_months: int = 12,
    validation_months: int = 0,
    calibration_ratio: float = 0.0,
    monitoring_ratio: float = 0.0,
    seed: int = 42,
    deduplicate_ids: bool = True,
) -> TemporalSplitResult:
    """
    Build chronological train / calibration (C) / validation / monitoring (V) / monthly test splits
    following Proposal 12/2026 Table 3 and Figure 1.
    """
    work = metadata_df.copy()
    work["_orig_pos"] = np.arange(len(work))
    work["_ts"] = pd.to_datetime(work[timestamp_col])
    work = work.sort_values("_ts", kind="mergesort")

    if deduplicate_ids and id_col in work.columns:
        work = work.drop_duplicates(subset=[id_col], keep="first")

    work["_ym"] = work["_ts"].dt.to_period("M").astype(str)
    unique_months = sorted(work["_ym"].unique().tolist())

    if validation_months < 0:
        raise ValueError("validation_months must be >= 0.")
    if len(unique_months) <= initial_train_months + validation_months:
        raise ValueError(
            f"Only {len(unique_months)} unique months available; need > {initial_train_months + validation_months}."
        )

    train_months = unique_months[:initial_train_months]
    val_months = unique_months[initial_train_months : initial_train_months + validation_months]
    test_months = unique_months[initial_train_months + validation_months :]

    train_pool = work[work["_ym"].isin(train_months)]
    train_pool_pos = train_pool["_orig_pos"].to_numpy()
    train_pool_y = train_pool[label_col].astype(int).to_numpy()

    if calibration_ratio > 0.0:
        if not (0.0 < calibration_ratio < 0.5):
            raise ValueError("calibration_ratio must be in (0, 0.5).")
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=calibration_ratio, random_state=seed)
        tr_sub, cal_sub = next(splitter.split(train_pool_pos, train_pool_y))
        train_indices = train_pool_pos[tr_sub]
        cal_indices = train_pool_pos[cal_sub]
    else:
        train_indices = train_pool_pos
        cal_indices = np.array([], dtype=int)

    val_windows: List[Tuple[int, str, np.ndarray]] = [
        (idx, ym, work.loc[work["_ym"] == ym, "_orig_pos"].to_numpy())
        for idx, ym in enumerate(val_months, start=1)
    ]

    if monitoring_ratio < 0.0 or monitoring_ratio >= 0.5:
        raise ValueError("monitoring_ratio must be in [0, 0.5).")

    test_windows: List[Tuple[int, str, np.ndarray]] = []
    mon_windows: List[Tuple[int, str, np.ndarray]] = []
    for idx, ym in enumerate(test_months, start=1):
        w_sub = work.loc[work["_ym"] == ym]
        w_pos = w_sub["_orig_pos"].to_numpy()
        if monitoring_ratio > 0.0:
            w_y = w_sub[label_col].astype(int).to_numpy()
            mon_splitter = StratifiedShuffleSplit(n_splits=1, test_size=monitoring_ratio, random_state=seed + idx)
            stream_sub, mon_sub = next(mon_splitter.split(w_pos, w_y))
            test_windows.append((idx, ym, w_pos[stream_sub]))
            mon_windows.append((idx, ym, w_pos[mon_sub]))
        else:
            test_windows.append((idx, ym, w_pos))

    return TemporalSplitResult(
        train_indices=train_indices,
        calibration_indices=cal_indices,
        test_windows=test_windows,
        train_months=train_months,
        test_months=test_months,
        validation_windows=val_windows,
        validation_months=val_months,
        monitoring_windows=mon_windows,
    )


def create_stratified_random_split(
    y: np.ndarray,
    train_size: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a stratified random split with matched training size for RQ1/H1 comparison
    (Proposal 12/2026, Section 4.2).
    """
    y_arr = np.asarray(y, dtype=int)
    indices = np.arange(len(y_arr))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(indices, y_arr))
    return train_idx, test_idx


def enforce_spatial_malware_ratio(
    indices: np.ndarray,
    y: np.ndarray,
    target_ratio: float = 0.10,
    seed: int = 42,
) -> np.ndarray:
    """
    Downsample the majority class within a monthly window to match C3 target malware ratio (~10%)
    without duplicating samples (useful for D3 LAMDA curation in Proposal Section 6.2).
    """
    if not (0.0 < target_ratio < 1.0):
        raise ValueError("target_ratio must be in (0, 1).")

    rng = np.random.default_rng(seed)
    idx_arr = np.asarray(indices)
    y_sub = np.asarray(y)[idx_arr]

    mal_idx = idx_arr[y_sub == 1]
    ben_idx = idx_arr[y_sub == 0]
    n_mal, n_ben = len(mal_idx), len(ben_idx)
    if n_mal == 0 or n_ben == 0:
        return idx_arr

    current_ratio = n_mal / (n_mal + n_ben)
    if np.isclose(current_ratio, target_ratio, atol=1e-4):
        return idx_arr

    if current_ratio > target_ratio:
        desired_mal = max(1, min(int(round(n_ben * target_ratio / (1.0 - target_ratio))), n_mal))
        selected = np.concatenate([ben_idx, rng.choice(mal_idx, size=desired_mal, replace=False)])
    else:
        desired_ben = max(1, min(int(round(n_mal * (1.0 - target_ratio) / target_ratio)), n_ben))
        selected = np.concatenate([rng.choice(ben_idx, size=desired_ben, replace=False), mal_idx])

    return np.sort(selected)
