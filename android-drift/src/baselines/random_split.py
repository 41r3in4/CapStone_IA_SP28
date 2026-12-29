"""Reproducible stratified splits of Android metadata, without loading features.

Python 3.11+, standard library for CSV. Drebin NPZ directories require NumPy.
Required CSV columns: sample_id, label
(0/1), and timestamp (YYYY-MM, YYYY-MM-DD, or ISO datetime) or month (YYYY-MM).
Column names can be overridden. Optional sha256 is checked for duplicates;
multiple datasets require --dataset so D1 and D2 cannot be mixed accidentally.

Example (validation-size is a fraction of the WHOLE input, like test-size):
    python src/baselines/random_split.py --input metadata.csv --output data/splits/random_s42 \
        --test-size 0.2 --validation-size 0.1 --seed 42

Outputs contain zero-based source_row_index for aligning with the original
feature matrix, NOT new feature vectors. Keep the source CSV/matrix unchanged.
Duplicate feature vectors cannot be detected from metadata alone.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import Counter
from datetime import date, datetime
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


OUTPUT_COLUMNS = [
    "source_row_index", "sample_id", "label", "timestamp", "month", "sha256", "dataset"
]
SPLITTER_VERSION = "1.1.0"
RANDOM_ALGORITHM = "sha256-seed-label-id-v2"
HASH_ID = re.compile(r"[0-9a-fA-F]{64}")


def parse_month(value):
    """Use the source calendar month; do not infer dates or convert time zones."""
    if not isinstance(value, str):
        raise ValueError("Expected a date string")
    value = value.strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
        date.fromisoformat(value + "-01")
    elif re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        date.fromisoformat(value)
    elif re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ]", value):
        datetime.fromisoformat(value)
    else:
        raise ValueError(f"Invalid date {value!r}; expected YYYY-MM, YYYY-MM-DD or ISO datetime")
    return value[:7]


@lru_cache(maxsize=512)
def period_bounds(period):
    """Keep pooled Drebin periods intact, without inventing individual dates."""
    first, separator, last = period.partition("to")
    if parse_month(first) != first or (separator and (parse_month(last) != last or last <= first)):
        raise ValueError(f"Invalid observation period: {period!r}")
    return first, last if separator else first


def validate_rows(rows):
    """Apply the same identity, label and time checks to CSV and Python callers."""
    if not rows:
        raise ValueError("No metadata rows selected")
    seen_ids, seen_hashes, datasets = set(), set(), set()
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id != sample_id.strip():
            raise ValueError(f"Invalid sample ID at index {index}")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample ID {sample_id!r}")
        seen_ids.add(sample_id)
        datasets.add(row.get("dataset", ""))
        if len(datasets) > 1:
            raise ValueError("Multiple datasets found; select one using --dataset")
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError(f"{sample_id}: label must be 0 or 1")
        period = row.get("month")
        if not isinstance(period, str):
            raise ValueError(f"{sample_id}: missing month")
        period_bounds(period)
        timestamp = row.get("timestamp", period)
        if timestamp != period and parse_month(timestamp) != period:
            raise ValueError(f"{sample_id}: timestamp and month disagree")
        digest = row.get("sha256")
        if digest and (not isinstance(digest, str) or not HASH_ID.fullmatch(digest)):
            raise ValueError(f"{sample_id}: invalid SHA-256")
        # A hash can appear as the ID itself or in a separate column.
        keys = {digest.lower()} if digest else set()
        if HASH_ID.fullmatch(sample_id):
            keys.add(sample_id.lower())
        if seen_hashes.intersection(keys):
            raise ValueError(f"{sample_id}: duplicate SHA-256")
        seen_hashes.update(keys)


def load_metadata(path, *, id_column="sample_id", label_column="label",
                  time_column=None, dataset=None):
    """Validate metadata; never silently drop, relabel or deduplicate samples."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if not columns or len(columns) != len(set(columns)):
            raise ValueError("CSV must have a header with unique column names")
        selected_time = time_column or ("timestamp" if "timestamp" in columns else "month")
        required = {id_column, label_column, selected_time}
        if len(required) != 3:
            raise ValueError("ID, label and time must use distinct columns")
        if not required.issubset(columns):
            raise ValueError(f"Missing columns: {sorted(required - set(columns))}")
        if dataset is not None and "dataset" not in columns:
            raise ValueError("--dataset requires a dataset column in the input CSV")
        for row_index, row in enumerate(reader):
            line = row_index + 2
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV record {line}: malformed row")
            dataset_name = row.get("dataset", "").strip()
            if dataset is not None and dataset_name != dataset:
                continue
            sample_id = row[id_column].strip()
            label = row[label_column].strip()
            if label not in ("0", "1"):
                raise ValueError(f"CSV record {line}: label must be 0 or 1")
            timestamp = row[selected_time].strip()
            try:
                month = parse_month(timestamp)
                for column in ("month", "timestamp"):
                    if column in columns and column != selected_time and parse_month(row[column]) != month:
                        raise ValueError(f"{selected_time} and {column} disagree")
            except ValueError as error:
                raise ValueError(f"CSV record {line}: {error}") from error
            sha256 = row.get("sha256", "").strip().lower()
            rows.append(dict(source_row_index=row_index, sample_id=sample_id,
                             label=int(label), timestamp=timestamp, month=month,
                             sha256=sha256, dataset=dataset_name))
    validate_rows(rows)
    return rows


def _allocate(total, targets, minimum, limits):
    """Round exact quotas with bounds, assigning residuals by largest deficit."""
    counts = [min(limit, max(minimum, math.floor(target)))
              for limit, target in zip(limits, targets)]
    while sum(counts) < total:
        candidates = (i for i, n in enumerate(counts) if n < limits[i])
        counts[max(candidates, key=lambda i: targets[i] - counts[i])] += 1
    while sum(counts) > total:
        candidates = (i for i, n in enumerate(counts) if n > minimum)
        counts[max(candidates, key=lambda i: counts[i] - targets[i])] -= 1
    return counts


def random_split(rows, *, test_size=0.2, validation_size=0.0, seed=42):
    """Return disjoint train/validation/test lists, stratified by binary label.

    Round global sizes first, then allocate both classes within those sizes.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if (any(type(v) not in (int, float) for v in (test_size, validation_size))
            or not math.isfinite(test_size) or not math.isfinite(validation_size)
            or not 0 < test_size < 1 or not 0 <= validation_size < 1
            or test_size + validation_size >= 1):
        raise ValueError("Require 0 < test_size < 1, validation_size >= 0 and their sum < 1")
    validate_rows(rows)
    test_size, validation_size = Fraction(str(test_size)), Fraction(str(validation_size))
    names = ["train"] + (["validation"] if validation_size else []) + ["test"]
    fractions = [1 - test_size - validation_size]
    if validation_size:
        fractions.append(validation_size)
    fractions.append(test_size)
    total = len(rows)
    malware = sum(row["label"] for row in rows)
    if min(malware, total - malware) < len(names):
        raise ValueError(f"Each class needs at least {len(names)} samples for these splits")
    sizes = _allocate(total, [total * f for f in fractions], 2, [total] * len(names))
    positives = _allocate(malware, [Fraction(n * malware, total) for n in sizes],
                          1, [n - 1 for n in sizes])
    quotas = ([n - p for n, p in zip(sizes, positives)], positives)
    partitions = {name: [] for name in ("train", "validation", "test")}
    for label in (0, 1):
        # A specified SHA-256 ordering is portable across Python/OS versions.
        # Sorting by ID first also makes the (very unlikely) hash ties stable.
        group = sorted((row for row in rows if row["label"] == label),
                       key=lambda row: row["sample_id"])
        group.sort(key=lambda row: hashlib.sha256(
            f"{seed}\0{label}\0{row['sample_id']}".encode("utf-8")).digest())
        offset = 0
        for name, count in zip(names, quotas[label]):
            partitions[name].extend(group[offset:offset + count])
            offset += count
    # Stable manifests; the randomness is in membership, not output ordering.
    return {name: sorted(group, key=lambda row: row["sample_id"])
            for name, group in partitions.items()}


def describe(rows):
    counts = Counter(row["label"] for row in rows)
    months = sorted({row["month"] for row in rows})
    return dict(samples=len(rows), benign=counts[0], malware=counts[1],
                malware_ratio=counts[1] / len(rows) if rows else None,
                first_month=min((period_bounds(m)[0] for m in months), default=None),
                last_month=max((period_bounds(m)[1] for m in months), default=None))


def write_csv(path, rows, columns=OUTPUT_COLUMNS):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8", newline="\n")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(path, source_files=None, *, input_digest=None):
    source_files = source_files or [Path(__file__)]
    return dict(input=str(Path(path).resolve()), input_sha256=input_digest or file_sha256(path),
                splitter_version=SPLITTER_VERSION,
                implementation_sha256={source.name: file_sha256(source) for source in source_files},
                python_version=sys.version.split()[0], source_row_index_base=0,
                timestamp_policy="source calendar month; no timezone conversion")


def add_input_arguments(parser):
    parser.add_argument("--config", type=Path, help="JSON config; paths inside it are relative to the config file")
    parser.add_argument("--input", type=Path, help="Metadata CSV or one Drebin directory of selected NPZ files")
    parser.add_argument("--output", type=Path, help="New directory; existing paths are refused")
    parser.add_argument("--id-column", default="sample_id")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--time-column", help="Default: timestamp, otherwise month")
    parser.add_argument("--dataset", help="Select an exact value from the dataset column, e.g. D2")
    parser.add_argument("--deduplicate-vectors", action=argparse.BooleanOptionalAction, default=False,
                        help="Drebin NPZ only: keep earliest occurrence of each identical feature vector")
    parser.add_argument("--expected-input-sha256", help="Refuse input whose file hash differs from this SHA-256")


def parse_arguments(parser):
    """Merge JSON defaults and explicit CLI overrides, rejecting misspelled keys."""
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path)
    config_path = preliminary.parse_known_args()[0].config
    if config_path is not None:
        try:
            def unique_keys(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError(f"Duplicate config key: {key}")
                    result[key] = value
                return result

            values = json.loads(config_path.read_text(encoding="utf-8-sig"),
                                object_pairs_hook=unique_keys)
            if not isinstance(values, dict):
                raise ValueError("Config must be a JSON object")
            actions = {action.dest: action for action in parser._actions
                       if action.dest not in ("config", "help")}
            if set(values) - actions.keys():
                raise ValueError(f"Unknown config keys: {sorted(set(values) - actions.keys())}")
            for key, value in values.items():
                action = actions[key]
                if value is None:
                    if action.default is not None:
                        raise ValueError(f"Config {key} cannot be null")
                    continue
                if isinstance(action, argparse.BooleanOptionalAction):
                    valid = isinstance(value, bool)
                elif action.type is int:
                    valid = isinstance(value, int) and not isinstance(value, bool)
                elif action.type is float:
                    valid = isinstance(value, (int, float)) and not isinstance(value, bool)
                else:
                    valid = isinstance(value, str)
                if not valid:
                    raise ValueError(f"Invalid config type for {key}")
                if action.type is Path:
                    configured = Path(value)
                    values[key] = (config_path.resolve().parent / configured).resolve()
                elif action.type is not None:
                    values[key] = action.type(value)
            parser.set_defaults(**values)
        except (ValueError, OSError, OverflowError) as error:
            parser.error(f"Cannot load config: {error}")
    args = parser.parse_args()
    if args.input is None or args.output is None:
        parser.error("input and output must be supplied via CLI or --config")
    if args.expected_input_sha256 is not None:
        args.expected_input_sha256 = args.expected_input_sha256.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", args.expected_input_sha256):
            parser.error("expected-input-sha256 must contain 64 hexadecimal characters")
    return args


def write_checksums(directory):
    """Hash portable outputs; summary.json contains machine-specific provenance."""
    hashes = {path.relative_to(directory).as_posix(): file_sha256(path)
              for path in sorted(directory.rglob("*"))
              if path.is_file() and path.name not in ("summary.json", "checksums.json")}
    write_json(directory / "checksums.json", hashes)
    return hashes


def load_drebin(root):
    """Read labels and array headers only. IDs match driftlab.drebin.load_spec."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from driftlab import drebin
    except ImportError as error:
        raise ValueError("Drebin input needs the project driftlab module and NumPy. "
                         "Install android-drift/requirements.txt") from error
    finally:
        sys.path.pop(0)
    files = sorted(root.glob("*_selected.npz"))
    if not files:
        raise ValueError(f"No *_selected.npz files in {root}")
    mapping = drebin.family_mapping(root)
    hashes = {"family_idx.json": file_sha256(root / "family_idx.json")}
    rows, previous_end, width = [], None, None
    for path in files:
        match = drebin.PATTERN.fullmatch(path.name)
        if not match:
            raise ValueError(f"Invalid Drebin filename: {path.name}")
        period = path.name.removesuffix("_selected.npz")
        first, last = period_bounds(period)
        if previous_end and first <= previous_end:
            raise ValueError(f"Overlapping source periods at {path.name}")
        previous_end = last
        try:
            entries = drebin.describe_npz(path)
            if (set(entries) != {"X_train", "y_train", "y_mal_family"}
                    or any(entry["object"] for entry in entries.values())):
                raise ValueError("Unexpected array names or object arrays")
            shape = entries["X_train"]["shape"]
            labels, _ = drebin.read_labels(path, mapping)
        except (zipfile.BadZipFile, EOFError, ValueError, KeyError) as error:
            raise ValueError(f"Invalid Drebin archive {path.name}: {error}. "
                             "Check that Git LFS downloaded the actual NPZ file.") from error
        if (len(shape) != 2 or not len(labels) or shape[0] != len(labels)
                or shape[1] < 1 or width is not None and shape[1] != width):
            raise ValueError(f"Inconsistent X_train/labels or feature dimensions in {path.name}")
        width = shape[1]
        hashes[path.name] = file_sha256(path)
        for i, label in enumerate(labels):
            rows.append(dict(source_row_index=len(rows), sample_id=f"{root.name}:{path.name}:row:{i}",
                             label=int(label != 0), timestamp=period, month=period,
                             sha256="", dataset=root.name))
    return rows, hashes, Path(drebin.__file__)


def deduplicate_vectors(root, rows, files):
    """Scan in source order. Later labels never affect which training rows survive."""
    import numpy as np
    from driftlab.drebin import numeric_blocks

    kept, first_labels, conflicts = [], {}, set()
    position = 0
    dtype = None
    for name in files:
        try:
            for _, block in numeric_blocks(root / name):
                if dtype is None:
                    dtype = block.dtype
                if block.dtype != dtype or not np.isfinite(block).all():
                    raise ValueError(f"Incompatible dtype or nonfinite feature values in {name}")
                if block.dtype.kind == "f":
                    block = block.copy()
                    block[block == 0] = 0  # Canonicalize signed zero.
                for vector in block:
                    key = hashlib.sha256(vector).digest()
                    row = rows[position]
                    position += 1
                    if key not in first_labels:
                        kept.append(row)
                        first_labels[key] = row["label"]
                    elif first_labels[key] != row["label"]:
                        conflicts.add(key)
        except (zipfile.BadZipFile, EOFError) as error:
            raise ValueError(f"Cannot read feature data in {name}: {error}") from error
    if position != len(rows):
        raise ValueError("Feature scan did not cover the source rows")
    return kept, dict(before=describe(rows), after=describe(kept), removed=len(rows) - len(kept),
                      conflicting_label_groups=len(conflicts), policy="first source row per equal vector")


def read_input(args, *scripts):
    sources = [Path(__file__).resolve(), *scripts]
    if args.input.is_dir():
        if (args.dataset is not None or args.time_column is not None
                or args.id_column != "sample_id" or args.label_column != "label"):
            raise ValueError("Column selection and --dataset apply to CSV inputs only")
        root = args.input.resolve()
        rows, hashes, adapter = load_drebin(root)
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
        info = provenance(root, [*sources, adapter], input_digest=digest)
        info.update(input_format="drebin_npz", source_sha256=hashes,
                    source_order=sorted(name for name in hashes if name.endswith(".npz")),
                    id_policy="Directory name, file and zero-based row. APK hashes unavailable.",
                    timestamp_policy="Filename periods only. Pooled rows have no individual month.")
    else:
        if args.deduplicate_vectors:
            raise ValueError("--deduplicate-vectors requires a Drebin NPZ directory")
        info = provenance(args.input, sources)
        info["input_format"] = "csv"
    if args.expected_input_sha256 and info["input_sha256"] != args.expected_input_sha256:
        raise ValueError("Input SHA-256 mismatch. Check dataset version and file line endings.")
    if info["input_format"] == "csv":
        rows = load_metadata(args.input, id_column=args.id_column, label_column=args.label_column,
                             time_column=args.time_column, dataset=args.dataset)
    elif args.deduplicate_vectors:
        rows, audit = deduplicate_vectors(root, rows, info["source_order"])
        info["vector_deduplication"] = audit
        print(f"Removed {audit['removed']} repeated vectors. "
              f"Groups with conflicting labels: {audit['conflicting_label_groups']}")
    return rows, info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(parser)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.0,
                        help="Fraction of ALL selected samples; default: no validation holdout")
    parser.add_argument("--seed", type=int, default=42)
    args = parse_arguments(parser)
    try:
        rows, info = read_input(args)
        partitions = random_split(rows, test_size=args.test_size,
                                  validation_size=args.validation_size, seed=args.seed)
        summary = dict(method="stratified_random", algorithm=RANDOM_ALGORITHM, **info,
                       config={key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
                       selected=describe(rows), splits={name: describe(group)
                                                       for name, group in partitions.items()},
                       notes=["Train and test may contain samples from the same years.",
                              "Global sizes rounded before stratification, both classes in each requested split.",
                              "Fit preprocessing only on train.csv IDs.",
                              "Metadata does not detect duplicate feature vectors."])
        args.output.mkdir(parents=True, exist_ok=False)
        for name, group in partitions.items():
            write_csv(args.output / f"{name}.csv", group)
        write_csv(args.output / "split_report.csv",
                  [dict(split=name, **describe(group)) for name, group in partitions.items()],
                  ["split", "samples", "benign", "malware", "malware_ratio", "first_month", "last_month"])
        summary["output_sha256"] = write_checksums(args.output)
        write_json(args.output / "summary.json", summary)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")
    for name, group in partitions.items():
        print(f"{name}: {len(group)} samples")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()


def matched_v2(split, labels, seed):
    import numpy as np
    from src.evaluation.tesseract_protocol import create_stratified_random_split
    pool = np.concatenate([split.train_indices] + [ix for _,_,ix in split.test_windows])
    train, test = create_stratified_random_split(labels[pool], len(split.train_indices), seed)
    return pool[train], pool[test]
