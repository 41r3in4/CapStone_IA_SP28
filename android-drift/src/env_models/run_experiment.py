"""Run Linear SVM and PyTorch MLP baselines on synthetic or CSR drift data (Random vs Temporal B0)."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.env_models.linear_svm import LinearSVMModel
from src.env_models.mlp_model import MLPModel
from src.env_models.synthetic_data import (
    apply_scaler,
    fit_train_only_scaler,
    generate_synthetic_csv,
    load_csr_dataset,
    load_synthetic_csv,
)

PREDICTION_FIELDS = ["sample_id", "month", "y_true", "y_pred", "score", "model", "seed"]


def compute_aut(values):
    """Area Under Time (TESSERACT-style trapezoidal mean over consecutive test months)."""
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.mean((arr[:-1] + arr[1:]) / 2.0))


def _write_predictions_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _plot_f1_over_time(summary, output_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = {
        "linear_svm": {"label": "Linear SVM (Temporal B0)", "color": "#1f77b4", "marker": "o"},
        "mlp": {"label": "PyTorch MLP (Temporal B0)", "color": "#d62728", "marker": "s"},
    }

    for model_name, style in styles.items():
        monthly = summary["temporal_split"][model_name]["monthly"]
        months = [r["month"] for r in monthly]
        f1s = [r["f1"] for r in monthly]
        aut = summary["temporal_split"][model_name]["aut_f1"]
        rand_f1 = summary["random_split_f1"][model_name]

        ax.plot(
            months,
            f1s,
            marker=style["marker"],
            color=style["color"],
            linewidth=2,
            label=f"{style['label']} (AUT={aut:.3f})",
        )
        ax.axhline(
            rand_f1,
            color=style["color"],
            linestyle="--",
            alpha=0.45,
            label=f"{model_name} Random Split F1={rand_f1:.3f}",
        )

    ax.set_title("Baseline B0 (Frozen) vs Random Split — Monthly F1 under Concept Drift")
    ax.set_xlabel("Test Month")
    ax.set_ylabel("F1 Score (Malware)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return str(output_path)


def evaluate_temporal(model_name, model, ids, months, y, X, train_months, test_months, seed):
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
        scores = model.score_samples(X_scaled[idx])
        preds = model.predict(X_scaled[idx])
        f1 = float(f1_score(y[idx], preds, zero_division=0))
        monthly_rows.append({"month": str(month), "samples": int(len(idx)), "f1": round(f1, 4)})
        for sid, y_true, y_pred, sc in zip(ids[idx], y[idx], preds, scores):
            pred_rows.append(
                {
                    "sample_id": str(sid),
                    "month": str(month),
                    "y_true": int(y_true),
                    "y_pred": int(y_pred),
                    "score": float(sc),
                    "model": str(model_name),
                    "seed": int(seed),
                }
            )

    aut_f1 = compute_aut([r["f1"] for r in monthly_rows])
    result = {
        "model": model_name,
        "seed": int(seed),
        "train_seconds": round(train_seconds, 4),
        "aut_f1": round(aut_f1, 4) if aut_f1 is not None else None,
        "monthly": monthly_rows,
    }
    return result, pred_rows


def evaluate_random(model, y, X, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    center, scale = fit_train_only_scaler(X_tr)
    model.fit(apply_scaler(X_tr, center, scale), y_tr)
    preds = model.predict(apply_scaler(X_te, center, scale))
    return round(float(f1_score(y_te, preds, zero_division=0)), 4)


def run_all(
    data_path="data/synthetic_demo.csv",
    csr_dir=None,
    output_dir="runs/baseline_demo",
    seed=42,
    train_month_count=12,
    n_months=24,
    mlp_epochs=20,
    mlp_hidden=(256, 64),
    plot=True,
):
    if csr_dir is not None:
        ids, months, y, X, feature_names = load_csr_dataset(csr_dir)
        source_desc = str(csr_dir)
    else:
        data_file = Path(data_path)
        if not data_file.exists():
            generate_synthetic_csv(data_file, n_months=n_months, seed=seed)
        ids, months, y, X, feature_names = load_synthetic_csv(data_file)
        source_desc = str(data_file)

    unique_months = sorted(set(months))
    if len(unique_months) <= train_month_count:
        raise ValueError(
            f"Need more than {train_month_count} months for temporal split, got {len(unique_months)}"
        )
    train_months = unique_months[:train_month_count]
    test_months = unique_months[train_month_count:]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    svm_random_f1 = evaluate_random(LinearSVMModel(seed=seed), y, X, seed=seed)
    mlp_random_f1 = evaluate_random(
        MLPModel(X.shape[1], hidden_dims=mlp_hidden, epochs=mlp_epochs, seed=seed),
        y,
        X,
        seed=seed,
    )

    svm_temporal, svm_preds = evaluate_temporal(
        "linear_svm",
        LinearSVMModel(seed=seed),
        ids,
        months,
        y,
        X,
        train_months,
        test_months,
        seed=seed,
    )
    mlp_model_temporal = MLPModel(X.shape[1], hidden_dims=mlp_hidden, epochs=mlp_epochs, seed=seed)
    mlp_temporal, mlp_preds = evaluate_temporal(
        "mlp",
        mlp_model_temporal,
        ids,
        months,
        y,
        X,
        train_months,
        test_months,
        seed=seed,
    )

    _write_predictions_csv(out_dir / "predictions_linear_svm.csv", svm_preds)
    _write_predictions_csv(out_dir / "predictions_mlp.csv", mlp_preds)
    _write_predictions_csv(out_dir / "predictions_all.csv", svm_preds + mlp_preds)

    summary = {
        "data_source": source_desc,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "seed": int(seed),
        "mlp_device": str(mlp_model_temporal.device),
        "train_months": f"{train_months[0]}..{train_months[-1]}",
        "test_months": f"{test_months[0]}..{test_months[-1]}",
        "prediction_columns": PREDICTION_FIELDS,
        "random_split_f1": {"linear_svm": svm_random_f1, "mlp": mlp_random_f1},
        "temporal_split": {"linear_svm": svm_temporal, "mlp": mlp_temporal},
    }

    if plot:
        plot_path = _plot_f1_over_time(summary, out_dir / "f1_over_time.png")
        if plot_path:
            summary["plot_path"] = plot_path

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run Linear SVM & PyTorch MLP baselines on synthetic CSV or real CSR data"
    )
    parser.add_argument("--data", default="data/synthetic_demo.csv", help="Path to CSV dataset")
    parser.add_argument("--csr-dir", default=None, help="Optional CSR dataset directory (matrix.npz + metadata.csv)")
    parser.add_argument("--output", default="runs/baseline_demo", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--train-months", type=int, default=12, help="Number of initial training months")
    parser.add_argument("--n-months", type=int, default=24, help="Months to generate if synthetic CSV does not exist")
    parser.add_argument("--epochs", type=int, default=20, help="PyTorch MLP training epochs")
    parser.add_argument("--no-plot", action="store_true", help="Disable saving f1_over_time.png")
    args = parser.parse_args()

    summary = run_all(
        data_path=args.data,
        csr_dir=args.csr_dir,
        output_dir=args.output,
        seed=args.seed,
        train_month_count=args.train_months,
        n_months=args.n_months,
        mlp_epochs=args.epochs,
        plot=not args.no_plot,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
