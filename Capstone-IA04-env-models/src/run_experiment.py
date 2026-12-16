"""Run Linear SVM and MLP baselines on synthetic drift data (Random vs Temporal split)."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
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
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    center, scale = fit_train_only_scaler(X_tr)
    model.fit(apply_scaler(X_tr, center, scale), y_tr)
    preds = model.predict(apply_scaler(X_te, center, scale))
    return round(float(f1_score(y_te, preds, zero_division=0)), 4)


def run_all(data_path="data/synthetic_demo.csv", output_dir="runs/baseline_demo", seed=42):
    data_file = Path(data_path)
    if not data_file.exists():
        generate_synthetic_csv(data_file, seed=seed)

    ids, months, y, X, _ = load_synthetic_csv(data_file)
    unique_months = sorted(set(months))
    train_months = unique_months[:12]
    test_months = unique_months[12:]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
        "train_months": f"{train_months[0]}..{train_months[-1]}",
        "test_months": f"{test_months[0]}..{test_months[-1]}",
        "random_split_f1": {"linear_svm": svm_random_f1, "mlp": mlp_random_f1},
        "temporal_split": {"linear_svm": svm_temporal, "mlp": mlp_temporal},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Linear SVM & MLP baselines on synthetic data")
    parser.add_argument("--data", default="data/synthetic_demo.csv", help="Path to synthetic CSV")
    parser.add_argument("--output", default="runs/baseline_demo", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    summary = run_all(args.data, args.output, args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
