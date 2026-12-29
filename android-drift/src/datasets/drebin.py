"""Read and validate splits against the original Drebin feature rows."""
import csv
import json

import numpy as np
from scipy import sparse

from driftlab.drebin import numeric_blocks
from src.baselines.random_split import file_sha256


def read_json(path):
    """Đọc cấu hình hoặc kết quả JSON, kể cả file UTF-8 có BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_indices(folder, name, summary, rows, seen, period=None):
    """Ghép CSV với NPZ qua chỉ số dòng gốc, rồi đối chiếu ID, nhãn và kỳ quan sát."""
    path = folder / name
    if file_sha256(path) != summary["output_sha256"].get(name):
        raise ValueError(f"File chia đã thay đổi hoặc thiếu checksum: {path}")
    indices = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream, strict=True):
            i = int(item["source_row_index"])
            if not 0 <= i < len(rows) or seen[i]:
                raise ValueError(f"Chỉ số ngoài phạm vi hoặc bị trùng: {path}, dòng nguồn {i}")
            source = rows[i]
            if any(item[k] != str(source[k]) for k in ("sample_id", "month", "label", "dataset")):
                raise ValueError(f"ID, kỳ hoặc nhãn không khớp NPZ tại {path}, dòng nguồn {i}")
            if period is not None and item["month"] != period:
                raise ValueError(f"Sai kỳ quan sát tại {path}, cần {period}")
            seen[i] = True
            indices.append(i)
    if not indices:
        raise ValueError(f"Tập rỗng: {path}")
    return np.array(indices, dtype=np.int64)


def load_features(root, files, n):
    """Đọc đặc trưng từng khối vào ma trận thưa CSR theo đúng thứ tự dòng trước khi lọc."""
    chunks = []
    for name in files:
        for _, block in numeric_blocks(root / name):
            if not np.isfinite(block).all():
                raise ValueError(f"Đặc trưng không hữu hạn trong {name}")
            chunks.append(sparse.csr_matrix(block, dtype=np.float32))
    X = sparse.vstack(chunks, format="csr")
    if X.shape[0] != n:
        raise ValueError("Số dòng đặc trưng không khớp số nhãn gốc.")
    print(f"X có kích thước {X.shape}, lưu dạng CSR.", flush=True)
    return X


def clean_v2(root, year, last, out):
    """Chronological, global CSR dedup. Within a file, retain source row order."""
    import hashlib
    import pandas as pd
    from driftlab.drebin import family_mapping, read_labels

    mapping = family_mapping(root)
    periods = [str(year)] + [f"{y}-{m:02}" for y in range(year+1, last+1)
                             for m in range(1, 13)]
    files = [f"{year}-01to{year}-12_selected.npz"] + [
        f"{month}_selected.npz" for month in periods[1:]]
    if set(files) != {p.name for p in root.glob("*.npz")}:
        raise ValueError("Unexpected or missing NPZ files")
    seen, chunks, records, stats = {}, [], [], []
    for period, name in zip(periods, files):
        path = root / name
        labels, _ = read_labels(path, mapping)
        offset = kept = conflicts = malware = 0
        for _, block in numeric_blocks(path):
            if not np.isfinite(block).all():
                raise ValueError(name)
            x = sparse.csr_matrix(block, dtype=np.float32)
            keep = []
            for i in range(x.shape[0]):
                family = int(labels[offset+i])
                sl = slice(x.indptr[i], x.indptr[i+1])
                h = hashlib.sha256(x.indices[sl].tobytes())
                h.update(x.data[sl].tobytes())
                key = h.digest()
                if key in seen:
                    conflicts += int(seen[key] != family)
                    continue
                seen[key] = family
                keep.append(i)
                malware += int(family != 0)
                records.append((f"{name}:{offset+i}", period, family, int(family != 0), key.hex()))
            chunks.append(x[keep])
            kept += len(keep)
            offset += len(x.indptr)-1
        if offset != len(labels) or not kept:
            raise ValueError(name)
        stats.append(dict(period=period, raw=offset, kept=kept, removed=offset-kept,
                          family_conflicts=conflicts, malware=malware, benign=kept-malware,
                          malware_ratio=malware/kept))
    X = sparse.vstack(chunks, format="csr")
    df = pd.DataFrame(records, columns=["sample_id","period","family","y_true","vector_sha256"])
    df["timestamp"] = pd.to_datetime(df.period.replace({str(year): f"{year}-12"}) + "-01")
    table = pd.DataFrame(stats)
    out.mkdir(parents=True, exist_ok=True)
    table.iloc[:, :5].to_csv(out/"dedup_report.csv", index=False)
    table.drop(columns=["family_conflicts"]).to_csv(out/"monthly_distribution.csv", index=False)
    summary = table.sum(numeric_only=True).drop("malware_ratio").astype(int).to_dict()
    summary.update(features=X.shape[1], families_mapped=len(mapping), family_verified=True,
                   csr_bytes=X.data.nbytes + X.indices.nbytes + X.indptr.nbytes)
    import psutil
    mem = psutil.Process().memory_info()
    summary.update(rss_bytes=mem.rss, peak_process_bytes=getattr(mem, "peak_wset", None))
    (out/"dataset_stats.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
    return X, df


def audit_lamda(root, out, seed):
    import pandas as pd
    from src.evaluation.tesseract_protocol import enforce_spatial_malware_ratio
    files = sorted(root.glob("*.parquet"))
    parts = []
    for year in range(2021, 2024):
        for split in ("train", "test"):
            df = pd.read_parquet(root/f"{year}_{split}.parquet", columns=["hash","year_month","label"])
            if not df.year_month.str.fullmatch(f"{year}-(0[1-9]|1[012])").all() or not df.label.isin([0,1]).all():
                raise ValueError(year)
            parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    expected = set(pd.period_range("2021-01","2023-12",freq="M").astype(str))
    if set(data.year_month) != expected or data.hash.isna().any() or not data.hash.is_unique:
        raise ValueError("LAMDA requires all 36 months and unique hashes")
    out.mkdir(parents=True, exist_ok=True)
    # Match each Parquet record to source metadata without loading all years into RAM.
    by_hash = data.set_index("hash")
    matches = pd.Series(0, index=by_hash.index, dtype="int64")
    lookup = set(by_hash.index)
    added_errors = label_errors = month_errors = 0
    for chunk in pd.read_csv(root/"metadata.csv", usecols=["sha256","added","label","year_month"],
                             chunksize=50000):
        sub = chunk[chunk.sha256.map(lookup.__contains__)].set_index("sha256")
        if sub.empty:
            continue
        counts = sub.index.value_counts()
        matches.loc[counts.index] += counts.to_numpy(dtype=np.int64)
        expected_rows = by_hash.loc[sub.index]
        added = pd.to_datetime(sub.added, format="mixed", errors="coerce").dt.strftime("%Y-%m")
        added_errors += int((added != expected_rows.year_month).sum())
        label_errors += int((sub.label != expected_rows.label).sum())
        month_errors += int((sub.year_month != expected_rows.year_month).sum())
    provenance = dict(rows=len(data), missing=int((matches==0).sum()),
                      duplicate_metadata=int((matches>1).sum()), added_mismatch=added_errors,
                      month_mismatch=month_errors, label_mismatch=label_errors)
    print(provenance, flush=True)
    months, keep = {}, []
    for month, group in data.groupby("year_month"):
        ids = enforce_spatial_malware_ratio(group.index.to_numpy(), data.label.to_numpy(), seed=seed)
        keep.extend(ids)
        months[month] = dict(raw=len(group), malware=int(group.label.sum()), selected=len(ids),
                             selected_malware=int(data.loc[ids,"label"].sum()))
    sample = data.loc[keep].copy()
    sample["role"] = np.where(sample.year_month < "2022-01","train","test")
    sample.to_csv(out/f"sample_s{seed}.csv", index=False)
    report = dict(files=[p.name for p in files], seed=seed, months=months,
                  duplicate_hashes=int(data.hash.duplicated().sum()),
                  metadata_check=provenance, timestamp="year_month compared with added, event semantics unverified",
                  variance_filter="fit period unknown")
    (out/("metadata_audit.json" if seed == 42 else f"metadata_audit_s{seed}.json")).write_text(json.dumps(report, indent=2))
