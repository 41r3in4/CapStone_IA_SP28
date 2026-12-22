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
