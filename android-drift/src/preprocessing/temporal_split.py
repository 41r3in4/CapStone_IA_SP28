"""Split metadata into past training data and monthly future test manifests.

Shared input and output helpers live in src.baselines.random_split.
Python 3.11+, standard library for CSV. Drebin NPZ directories require NumPy.

D2 example (use 2012-01 / 2012-12 / 2018-12 for D1):
    python src/preprocessing/temporal_split.py --input metadata.csv --output data/splits/temporal_d2 \
        --train-start 2019-01 --train-end 2019-12 --test-end 2021-12

Optional --validation-months and --calibration-months reserve the LAST months
of the initial window, chronologically: train -> validation -> calibration.
These holdouts NEVER enter B0/B1 training plans. Default: use the entire initial
window for training. Do not fit vocabulary/scalers on validation/calibration/test.

plans.json maps B0, monthly B1 and six-month B1 to past-only manifests. It does
not train models. Every method must predict each test month BEFORE updating.
Missing months are rejected by default; allowing gaps does not make an ordinary
contiguous-month AUT calculation valid. Class ratios are reported, not changed.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.baselines.random_split import (
    add_input_arguments, describe, parse_arguments, parse_month, period_bounds,
    read_input, validate_rows, write_checksums, write_csv, write_json,
)


def month_number(value):
    if parse_month(value) != value:
        raise ValueError(f"Month boundaries must use YYYY-MM: {value!r}")
    return int(value[:4]) * 12 + int(value[5:]) - 1


def month_name(number):
    year, month = divmod(number, 12)
    return f"{year:04d}-{month + 1:02d}"


def temporal_split(rows, *, train_start, train_end, test_end=None,
                   validation_months=0, calibration_months=0, allow_missing_months=False):
    """Return disjoint metadata partitions, update plans and calendar audit.

    Input must already be restricted to the requested experiment window.
    A missing month is never silently replaced with another observed month.
    """
    validate_rows(rows)
    start, end = month_number(train_start), month_number(train_end)
    periods = {row["month"] for row in rows}
    if test_end is None:
        test_end = max(period_bounds(p)[1] for p in periods)
    last = month_number(test_end)
    if start > end or end >= last:
        raise ValueError("Require train_start <= train_end < test_end")
    if type(allow_missing_months) is not bool:
        raise ValueError("allow_missing_months must be boolean")
    if (type(validation_months) is not int or type(calibration_months) is not int
            or validation_months < 0 or calibration_months < 0
            or validation_months + calibration_months >= end - start + 1):
        raise ValueError("Holdout month counts must be nonnegative integers and leave training months")
    pooled = {period for period in periods if "to" in period}
    if pooled:
        if pooled != {f"{train_start}to{train_end}"}:
            raise ValueError("A pooled period must exactly match the initial training window")
        if validation_months or calibration_months:
            raise ValueError("Cannot reserve individual months inside a pooled training period")
    month_numbers = {p: month_number(p) for p in periods - pooled}
    by_month, pooled_train = defaultdict(list), []
    for row in rows:
        if row["month"] in pooled:
            pooled_train.append(row)
            continue
        number = month_numbers[row["month"]]
        if pooled and start <= number <= end:
            raise ValueError("Monthly records overlap the pooled training period")
        if not start <= number <= last:
            raise ValueError(f"Sample {row['sample_id']} is outside the requested experiment window")
        by_month[number].append(row)
    if not any(number > end for number in by_month):
        raise ValueError("No test samples after the initial window")
    missing = [month_name(number) for number in range(end + 1 if pooled else start, last + 1)
               if number not in by_month]
    if missing and not allow_missing_months:
        raise ValueError("Missing calendar months: " + ", ".join(missing)
                         + ". Fix the data or explicitly use --allow-missing-months.")
    partitions = {"train": pooled_train, "validation": [], "calibration": []}
    initial_months = () if pooled else range(start, end + 1)
    for number in initial_months:
        name = ("calibration" if number > end - calibration_months else
                "validation" if number > end - calibration_months - validation_months else "train")
        partitions[name].extend(by_month[number])
    for name, required in (("train", True), ("validation", validation_months > 0),
                           ("calibration", calibration_months > 0)):
        if required and {row["label"] for row in partitions[name]} != {0, 1}:
            raise ValueError(f"{name} must contain both classes; adjust the initial/holdout windows")
        partitions[name].sort(key=lambda row: (row["month"], row["sample_id"]))
    tests = {month_name(number): sorted(by_month[number], key=lambda row: row["sample_id"])
             for number in range(end + 1, last + 1)}
    plans, history = [], ["train.csv"]
    for offset, (month, group) in enumerate(tests.items()):
        # Freeze the past-only snapshot for each six-calendar-month block.
        if offset % 6 == 0:
            six_month_history = history.copy()
        plans.append(dict(
            test_month=month, test_file=f"test/{month}.csv", test_samples=len(group),
            methods={
                "B0": dict(train_files=["train.csv"], refit_before_test=(offset == 0)),
                "B1_monthly": dict(train_files=history.copy(), refit_before_test=True),
                "B1_6monthly": dict(train_files=six_month_history.copy(),
                                    refit_before_test=(offset % 6 == 0)),
            },
        ))
        if group:
            history.append(f"test/{month}.csv")
    audit = dict(missing_months=missing, pooled_train_period=next(iter(pooled), None),
                 observed_test_months=sum(bool(group) for group in tests.values()),
                 single_class_test_months=[month for month, group in tests.items()
                                           if group and len({r["label"] for r in group}) == 1])
    return partitions, tests, plans, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(parser)
    parser.add_argument("--train-start", help="First initial-training month, YYYY-MM")
    parser.add_argument("--train-end", help="Last initial-window month, YYYY-MM")
    parser.add_argument("--test-end", help="Last test month, YYYY-MM; default: latest input month")
    parser.add_argument("--validation-months", type=int, default=0)
    parser.add_argument("--calibration-months", type=int, default=0)
    parser.add_argument("--allow-missing-months", action=argparse.BooleanOptionalAction, default=False)
    args = parse_arguments(parser)
    if args.train_start is None or args.train_end is None:
        parser.error("train-start and train-end must be supplied via CLI or --config")
    try:
        rows, info = read_input(args, Path(__file__).resolve())
        partitions, tests, plans, audit = temporal_split(
            rows, train_start=args.train_start, train_end=args.train_end, test_end=args.test_end,
            validation_months=args.validation_months, calibration_months=args.calibration_months,
            allow_missing_months=args.allow_missing_months)
        report = [dict(split=name, **describe(group)) for name, group in partitions.items()]
        report.extend(dict(split=f"test/{month}", **describe(group)) for month, group in tests.items())
        summary = dict(method="monthly_temporal", algorithm="calendar-month-windows-v1",
                       **info,
                       config={key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
                       selected=describe(rows), test_months=len(tests),
                       splits={item["split"]: {k: v for k, v in item.items() if k != "split"}
                               for item in report}, **audit,
                       notes=["All methods share the same monthly test manifests.",
                              "Predict and score a month before using its labels for updates.",
                              "Validation/calibration remain excluded from all training plans.",
                              "Fit feature selection and preprocessing on permitted training IDs only.",
                              "Class ratios are preserved; inspect suitability for the evaluation protocol.",
                              "Metadata does not detect duplicate feature vectors.",
                              "Do not collapse missing months when calculating AUT."])
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "test").mkdir()
        for name, group in partitions.items():
            write_csv(args.output / f"{name}.csv", group)
        for month, group in tests.items():
            write_csv(args.output / "test" / f"{month}.csv", group)
        write_csv(args.output / "split_report.csv", report,
                  ["split", "samples", "benign", "malware", "malware_ratio", "first_month", "last_month"])
        write_json(args.output / "plans.json", plans)
        summary["output_sha256"] = write_checksums(args.output)
        write_json(args.output / "summary.json", summary)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")
    if audit["missing_months"]:
        print("Warning: missing months listed in summary.json. Review AUT handling.", file=sys.stderr)
    if audit["single_class_test_months"]:
        print("Warning: some test months have one class; define zero-denominator metrics.", file=sys.stderr)
    print(f"train: {len(partitions['train'])} samples; test: {len(tests)} calendar months")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()


def split_v2(df, config, seed):
    import pandas as pd
    import numpy as np
    from src.evaluation.tesseract_protocol import create_temporal_splits, validate_tesseract_constraints
    year = config["train_year"]
    if "vector_sha256" in df and (df.vector_sha256.isna().any() or not df.vector_sha256.is_unique):
        raise ValueError("Duplicate or missing vector fingerprint")
    expected = pd.period_range(f"{year}-12", f"{config['last_year']}-12", freq="M")
    if sorted(df.timestamp.dt.to_period("M").unique()) != list(expected) or not df.sample_id.is_unique:
        raise ValueError("V2 calendar or ID mismatch")
    # A single annual NPZ is represented by its end date, never by 12 observed files.
    split = create_temporal_splits(df, initial_train_months=1, seed=seed,
        **{k:config[k] for k in ("validation_months","calibration_ratio","monitoring_ratio")})
    def frames(windows):
        return [(i,m,df.iloc[ix]) for i,m,ix in windows]
    groups = [split.train_indices, split.calibration_indices]
    for windows in (split.validation_windows, split.test_windows, split.monitoring_windows):
        groups.extend(ix for _,_,ix in windows)
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(df))):
        raise ValueError("Incomplete or overlapping V2 split")
    validate_tesseract_constraints(df.iloc[split.train_indices], frames(split.test_windows),
        calibration_df=df.iloc[split.calibration_indices], validation_windows=frames(split.validation_windows),
        monitoring_windows=frames(split.monitoring_windows), target_malware_ratio=None, fail_fast=True)
    return split
