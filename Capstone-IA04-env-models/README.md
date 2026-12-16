# Capstone-IA04-env-models — Môi trường Docker & Mô hình nền Linear SVM / MLP (IA27SP-08)

Dự án khởi đầu cho phần việc: **Thiết lập môi trường (Docker) và xây dựng Linear SVM, MLP bằng dữ liệu thử nghiệm**.

## Cấu trúc thư mục
- `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements.txt`: đóng gói môi trường Python 3.11 tái lập được.
- `src/synthetic_data.py`: sinh dữ liệu thử nghiệm 20 tháng có hiện tượng trôi dạt khái niệm (tỉ lệ mã độc ~10%).
- `src/linear_svm.py`: mô hình nền **Linear SVM** (`LinearSVC`, hỗ trợ dense & CSR).
- `src/mlp_model.py`: mô hình nền **MLP** (có sẵn `encode()` xuất vector ẩn `z` và `predict_proba()`).
- `src/run_experiment.py`: chạy so sánh **Random split** vs **Temporal split (12 tháng train → 8 tháng test)** và xuất `predictions_*.csv` tương thích module Metrics/AUT.
- `tests/test_models.py`: bộ unit test tự động.
