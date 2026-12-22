"""Time windows and area under the performance curve."""
from driftlab.metrics import aut


def select_window(months, start):
    """Chọn 24 tháng liên tiếp. D1 cần chỉ định trước, D2 tự dùng toàn bộ 24 tháng."""
    if start is None:
        return months if len(months) == 24 else []
    if start not in months or months.index(start) + 24 > len(months):
        raise ValueError("Tháng bắt đầu không tạo được cửa sổ đủ 24 tháng.")
    i = months.index(start)
    return months[i:i+24]


def summarize(random_result, monthly, window):
    """Tính AUT trước khi làm tròn và chỉ tính chênh lệch H1 khi có đủ 24 tháng."""
    random_f1 = random_result[0]["f1"]
    f1 = {row["window"]: row["f1"] for row in monthly}
    aut24 = aut([f1[m] for m in window])
    gap = None if random_f1 is None or aut24 is None else random_f1 - aut24
    return dict(random_f1=random_f1, b0_aut_f1_full=aut(list(f1.values())),
                b0_aut_fnr_full=aut([row["fnr"] for row in monthly]),
                b0_aut_f1_24=aut24, random_minus_b0_24=gap)
