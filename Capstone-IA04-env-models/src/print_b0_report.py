import argparse
import json
from pathlib import Path


def summarize_dataset(path: Path, label: str):
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== {label}: {d.get('data_path')} ===")
    print(
        f"Samples: {d.get('total_samples')} | Features: {d.get('num_features')} | "
        f"Train: {d.get('train_months')} | Test: {d.get('test_months')}"
    )
    rand_f1 = d.get("random_split_f1", {})
    temp_map = d.get("temporal_split", {})

    for m_name, t_info in temp_map.items():
        r_score = rand_f1.get(m_name)
        aut = t_info.get("aut_f1")
        t_sec = t_info.get("train_seconds")
        monthly = t_info.get("monthly", [])
        first_m = monthly[0] if monthly else None
        last_m = monthly[-1] if monthly else None
        min_m = min(monthly, key=lambda x: x["f1"]) if monthly else None
        max_m = max(monthly, key=lambda x: x["f1"]) if monthly else None
        gap = round(float(r_score) - float(aut), 4) if (r_score is not None and aut is not None) else None

        print(
            f"  - {m_name:10s} | Random F1: {r_score} | AUT(F1): {aut} | Gap(R-T): {gap} | "
            f"TrainTime: {t_sec}s | TestMonths: {len(monthly)}"
        )
        if first_m and last_m and min_m and max_m:
            print(
                f"    First: {first_m['month']} (F1={first_m['f1']}, n={first_m['samples']}) | "
                f"Last: {last_m['month']} (F1={last_m['f1']}, n={last_m['samples']}) | "
                f"Min: {min_m['month']} (F1={min_m['f1']}) | Max: {max_m['month']} (F1={max_m['f1']})"
            )


def main():
    p = argparse.ArgumentParser(description="Print B0 comparison summary from D1 and D2 JSON files")
    p.add_argument("--d1", required=True, help="Path to D1 summary.json")
    p.add_argument("--d2", required=True, help="Path to D2 summary.json")
    args = p.parse_args()
    summarize_dataset(Path(args.d1), "D1")
    print()
    summarize_dataset(Path(args.d2), "D2")


if __name__ == "__main__":
    main()