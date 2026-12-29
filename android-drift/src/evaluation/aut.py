"""Area Under Time (AUT) module — IA27SP-08 (Proposal 12/2026, Eq. 5 & Table 4)."""
from driftlab.metrics import aut

try:
    from .metrics import (
        compute_aut,
        compute_aut_table_per_seed,
        compute_rolling_12m_aut,
        compute_rolling_12m_aut_table,
    )
except ImportError:  # pragma: no cover - allows minimal env without numpy/sklearn/pandas
    compute_aut = None  # type: ignore[assignment]
    compute_aut_table_per_seed = None  # type: ignore[assignment]
    compute_rolling_12m_aut = None  # type: ignore[assignment]
    compute_rolling_12m_aut_table = None  # type: ignore[assignment]


def select_window(months, start):
    """Select 24 consecutive test months starting at `start` (or all 24 months if `start` is None)."""
    if start is None:
        return months if len(months) == 24 else []
    if start not in months or months.index(start) + 24 > len(months):
        raise ValueError("Start month does not yield a full 24-month window.")
    i = months.index(start)
    return months[i : i + 24]


def summarize(random_result, monthly, window):
    """Compute AUT before rounding and compute Random-vs-B0 gap when a 24-month window is available."""
    random_f1 = random_result[0]["f1"]
    f1 = {row["window"]: row["f1"] for row in monthly}
    aut24 = aut([f1[m] for m in window])
    gap = None if random_f1 is None or aut24 is None else random_f1 - aut24
    return dict(
        random_f1=random_f1,
        b0_aut_f1_full=aut(list(f1.values())),
        b0_aut_fnr_full=aut([row["fnr"] for row in monthly]),
        b0_aut_f1_24=aut24,
        random_minus_b0_24=gap,
    )


def stationary_gap_ci(random_f1, monthly_f1, seed, draws=10000, mean_block=3):
    """Exploratory interval conditional on fixed Random F1 and fitted models."""
    import numpy as np
    values = np.asarray(monthly_f1, dtype=float)
    n = len(values)
    if n < 2 or mean_block < 1 or draws < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid stationary bootstrap parameters")
    rng = np.random.default_rng(seed)
    pos = rng.integers(n, size=draws)
    total = values[pos] / 2
    for month in range(1, n):
        restart = rng.random(draws) < 1 / mean_block
        pos = np.where(restart, rng.integers(n, size=draws), (pos+1) % n)
        total += values[pos] * (0.5 if month == n-1 else 1)
    return np.quantile(random_f1 - total/(n-1), [0.025, 0.975]).tolist()
