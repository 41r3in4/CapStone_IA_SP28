# Mô-đun AUT & Kiểm thử C1–C3 (Giai đoạn Chuẩn bị — Đề cương IA27SP-08, bản 12/2026)

Tài liệu này mô tả hai mô-đun đánh giá cốt lõi thuộc **Giai đoạn Chuẩn bị (Bảng 10 — phụ trách: Thịnh, Huyền)** trong Đề cương khóa luận tháng 12/2026:

1. **Mô-đun AUT (`src/evaluation/metrics.py`, `src/evaluation/aut.py`)**
2. **Mô-đun Kiểm thử C1–C3 & Chống rò rỉ dữ liệu (`src/evaluation/tesseract_protocol.py`, `src/evaluation/schema.py`)**

---

## 1. Thành phần đã cài đặt theo đúng Đề cương 12/2026

| Mô-đun | Đường dẫn | Chức năng chính | Tham chiếu Đề cương 12/2026 |
| :--- | :--- | :--- | :--- |
| Lược đồ & báo cáo | `src/evaluation/schema.py` | Chuẩn hóa bảng dự đoán model-agnostic (`REQUIRED_PREDICTION_COLUMNS`), `DeduplicationReport`, `ValidationReport` | Mục 6.1, Bảng 4 |
| Chỉ số tháng & AUT | `src/evaluation/metrics.py`, `src/evaluation/aut.py` | Giữ `measure()`, `select_window()`, `summarize()` cho B0/B1; tính `F1/FNR/FPR` theo tháng, **AUT hình thang** (`compute_aut`, `compute_aut_table_per_seed`) và **AUT đa cửa sổ 12 tháng** (`compute_rolling_12m_aut`, `compute_rolling_12m_aut_table` — `mean ± std`) | Mục 6.3 Bảng 4, Mục 6.7 PT. (5) |
| Kiểm thử C1–C3 & Chống rò rỉ | `src/evaluation/tesseract_protocol.py` | Kiểm thử tự động C1–C3 dừng chạy ngay (`TesseractViolationError`, `fail_fast=True`), kiểm thử từng tháng (`assert_monthly_tesseract_step`), khử trùng lặp vector giữ bản sớm nhất (`deduplicate_feature_vectors`), tách & cách ly tập kiểm định 6 tháng, tập hiệu chỉnh $\mathcal{C}$ (20%) và tập giám sát $\mathcal{V}$ (10%/tháng, `validate_monitoring_isolation`) | Mục 6.2–6.3 Bảng 3–4, Hình 1, Mục 6.4 & 6.7 |
| Cấu hình | `configs/rq1_config.yaml` | Tham số chia tập, C1–C3 `fail_fast`, AUT 12m trượt cho D1/D2/D3 | Bảng 3, Bảng 4 |
| Unit Tests | `tests/test_rq1_evaluation.py` | Kiểm thử tự động công thức AUT, AUT đa cửa sổ 12m, C1–C3 `fail_fast`, khử trùng CSR và cách ly tập $\mathcal{C}$ / Validation / $\mathcal{V}$ | MT2, Bảng 4, Bảng 10 |

> **Lưu ý về phạm vi so sánh (Mục 6.4 & Tóm tắt Đề cương 12/2026):** Mô-đun AUT độc lập với kiến trúc mô hình, được thiết kế để so sánh các cấu hình **(Tiêu chí chọn mẫu $S$ × Cơ chế cập nhật $U$)** trên **cùng một mô hình** (mô hình tương phản phân cấp của Chen và cs., cùng ngân sách nhãn 1% và 5%), với `Drebin-SVM` làm tham chiếu tĩnh ở RQ1.

---

## 2. Cài đặt thư viện & Chạy kiểm thử tự động

```powershell
# Từ thư mục gốc android-malware-drift/
python -m pip install -r requirements-evaluation.txt

# Chạy riêng bộ unit test cho Mô-đun AUT & Kiểm thử C1–C3
python -m unittest tests/test_rq1_evaluation.py -v

# Chạy toàn bộ bộ kiểm thử của dự án
python -m unittest discover -s tests -v
```
