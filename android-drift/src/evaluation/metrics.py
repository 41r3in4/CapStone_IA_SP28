"""Classification metrics with precision and recall for the positive class."""
from driftlab.metrics import metrics, ratio


def measure(y, predicted):
    """Dùng hàm đánh giá của nhóm, bổ sung Precision và Recall cho lớp Malware."""
    result = metrics(y, predicted)
    tp = result["tp"]
    result["precision"] = ratio(tp, tp + result["fp"])
    result["recall"] = ratio(tp, tp + result["fn"])
    return result
