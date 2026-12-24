import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def compute_dataset_stats(months, y, raw_samples=None):
    """Compute overall and monthly malware/benign counts after cleaning/deduplication."""
    y_arr = np.asarray(y, dtype=np.int8)
    months_arr = np.asarray(months, dtype=str)

    clean_total = int(len(y_arr))
    malware_total = int((y_arr == 1).sum())
    benign_total = int((y_arr == 0).sum())
    removed_duplicates = int(raw_samples - clean_total) if raw_samples is not None else None
    retention_rate = round(clean_total / max(int(raw_samples), 1) * 100.0, 2) if raw_samples is not None else None
    imbalance_ratio = round(benign_total / max(malware_total, 1), 2) if malware_total > 0 else None

    monthly_counts = []
    for m in sorted(set(months_arr)):
        mask = months_arr == m
        total_m = int(mask.sum())
        mal_m = int((y_arr[mask] == 1).sum())
        ben_m = int((y_arr[mask] == 0).sum())
        monthly_counts.append(
            {
                "month": str(m),
                "samples": total_m,
                "malware": mal_m,
                "benign": ben_m,
                "malware_rate": round(mal_m / max(total_m, 1), 4),
            }
        )

    return {
        "raw_samples": int(raw_samples) if raw_samples is not None else None,
        "clean_samples": clean_total,
        "removed_duplicates": removed_duplicates,
        "retention_rate_pct": retention_rate,
        "malware_samples": malware_total,
        "benign_samples": benign_total,
        "malware_rate": round(malware_total / max(clean_total, 1), 4),
        "benign_rate": round(benign_total / max(clean_total, 1), 4),
        "imbalance_ratio": imbalance_ratio,
        "monthly_counts": monthly_counts,
    }


def compute_stats_from_predictions_csv(csv_path: Path):
    """Compute test-set malware/benign counts quickly from an existing predictions_*.csv file."""
    months = []
    labels = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            months.append(str(row["month"]))
            labels.append(int(row["label"]))
    stats = compute_dataset_stats(months, labels, raw_samples=None)
    stats["source_file"] = str(csv_path)
    return stats


def save_dataset_stats(stats: dict, output_path: Path):
    """Save dataset statistics dictionary to a JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate a dedicated dataset_stats.json file from NPZ folder or predictions CSV."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", help="Path to NPZ dataset folder (e.g. data/gen_apigraph_drebin)")
    group.add_argument(
        "--from-predictions",
        help="Path to an existing predictions_*.csv file (fast, test split only)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON path (e.g. results/metrics/ia04/d1/dataset_stats.json)",
    )
    args = parser.parse_args()

    if args.from_predictions:
        stats = compute_stats_from_predictions_csv(Path(args.from_predictions))
    else:
        from src.datasets.ia04 import load_npz_folder

        _, months, y, X = load_npz_folder(Path(args.data))
        stats = compute_dataset_stats(months, y, raw_samples=None)
        stats["data_path"] = str(args.data)
        stats["num_features"] = int(X.shape[1])

    out = save_dataset_stats(stats, Path(args.output))
    print(f"[INFO] Đã lưu thống kê dữ liệu tại: {out}")
    print(
        f"[INFO] Còn lại {stats['clean_samples']} mẫu "
        f"(malware={stats['malware_samples']}, benign={stats['benign_samples']}, "
        f"IR={stats['imbalance_ratio']})."
    )


if __name__ == "__main__":
    main()
