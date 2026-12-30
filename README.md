# Capstone IA27SP-08

Phát hiện mã độc Android bền vững trước trôi dạt khái niệm.

## Review 1 V2 — Tái lập Chen trên D1

Nhóm đạt F1 trung bình **92,19%** trên 72 tháng, thấp hơn công bố 0,53 điểm phần trăm và đạt ngưỡng tái lập của MT1. Lượt chạy có 71 lần cập nhật và 14.200 truy vấn nhãn. Kết quả này được đánh giá riêng với B0 tĩnh của RQ1.

[Báo cáo PDF](android-drift/docs/Chen_D1_Review1.pdf) · [Excel](android-drift/results/v2/chen_replication_D1/Chen_D1.xlsx) · [Số liệu và nhật ký](android-drift/results/v2/chen_replication_D1/README.md) · [Hướng dẫn cho nhóm](android-drift/docs/CHEN_D1.md)

## Chạy và đánh giá các baseline

1. [Chia dữ liệu](android-drift/docs/DATA_SPLITTING.md) để tạo tập Random và Temporal từ cùng nguồn.
2. [Chạy Random và B0](android-drift/docs/RANDOM_AND_B0.md) với SVM và MLP. Nếu đã tạo đủ hai tập chia theo lệnh NPZ bên dưới, chuyển đến bước kiểm tra trong mục 3.2 và 4.2.
3. [Chạy B1](android-drift/docs/B1_RETRAINING.md) với cùng seed và tập Temporal. So sánh với B0 sau khi xác minh kết quả.

### Kết quả thử nghiệm RQ1

Các kết quả dưới đây dùng seed 42 và MLP 1 epoch. D1 có 72 tháng kiểm thử, D2 có 24 tháng. Đây là lần chạy thử trước khi tổng hợp nhiều seed.

[Báo cáo PDF](android-drift/docs/RQ1_random_b0_b1_seed42.pdf) · [Bản Word](android-drift/docs/RQ1_random_b0_b1_seed42.docx) · [Bảng F1](android-drift/results/metrics/f1_b0_b1_seed42.xlsx) · [Biểu đồ](android-drift/results/figures/)

### Cấu trúc trong `android-drift/`

| Thư mục | Nội dung |
|---|---|
| `configs/` | `dataset.yaml` chọn thư mục và năm của D1, D2, D3. `baseline.yaml` đặt mô hình, chu kỳ và epoch mặc định. `experiment.yaml` đặt seed và thư mục đầu ra. Ba file dùng cú pháp JSON hợp lệ trong YAML 1.2 để đọc bằng thư viện chuẩn. |
| `src/` | `datasets/` đọc dữ liệu, `preprocessing/` chia theo thời gian, `models/` huấn luyện, `baselines/` chạy Random, B0, B1, `evaluation/` tính chỉ số/xác minh kết quả và `env_models/` (Linear SVM + PyTorch MLP + synthetic runner gộp từ `Capstone-IA04-env-models`). |
| `data/` | Thư mục thống nhất cho cả 3 bộ dữ liệu qua Git LFS: `gen_apigraph_drebin/` (D1), `gen_androzoo_drebin/` (D2) và `lamda_baseline_2013_2025/` (D3 – LAMDA Parquet + `metadata.csv`). `raw/` và `processed/` dành cho bước chuẩn bị dữ liệu. `splits/` chứa tập chia cục bộ. |
| `results/` | `figures/` và `metrics/` chứa hình và bảng tổng hợp. Mỗi lượt chạy tạo thư mục riêng trong `metrics/b0/` hoặc `metrics/b1/`. Git bỏ qua dữ liệu từng lượt và `logs/`. |
| `docs/`, `tests/` | Hướng dẫn (gồm `ENV_MODELS.md` cho môi trường PyTorch/Docker Compose) và kiểm thử. `experiments/`, `notebooks/` và `src/visualization/` dành cho phần mở rộng của nhóm. |

Mã trong `src/` dùng lại `driftlab/` của nhóm. Giữ hai thư mục cùng cấp khi chuyển cấu trúc. Bộ thư viện cố định cho Python 3.12 (baseline nhẹ) nằm trong `requirements-baselines.txt`; môi trường PyTorch đầy đủ dùng `requirements-torch.txt`, `Dockerfile.torch` và `docker-compose.yml`. File `requirements.txt` vẫn phục vụ luồng chạy tối thiểu của dự án.

Để kiểm tra lịch B1 bằng Docker từ gốc repo, chạy hai lệnh sau. Image chỉ chứa mã, cấu hình và ví dụ nhỏ.

```console
docker build -t drift-baselines android-drift
docker run --rm drift-baselines
```

## Chạy thử bộ chia dữ liệu sau khi clone

Ví dụ CSV chạy với Python 3.11 trở lên và chỉ dùng thư viện chuẩn.
Để đọc trực tiếp các thư mục NPZ của D1/D2, cài thêm NumPy theo hướng dẫn bên dưới.

Sau khi clone repository, mở terminal tại thư mục chứa README này:

```console
python android-drift/src/baselines/random_split.py --config android-drift/configs/splits/random_demo.json
python android-drift/src/preprocessing/temporal_split.py --config android-drift/configs/splits/temporal_demo.json
```

Trên Windows, nếu lệnh `python` chưa có, dùng `py -3.11` thay cho `python`.
Trên Linux/macOS có thể dùng `python3`. Kiểm tra phiên bản bằng `python --version`.

Dữ liệu ví dụ đi kèm có **144 mẫu giả lập trong 36 tháng (2019–2021)**,
mỗi tháng 3 Benign và 1 Malware. Kết quả dùng kiểm tra quy trình chia dữ liệu.

Kết quả được lưu tại:

- `android-drift/data/splits/random_demo/`
- `android-drift/data/splits/temporal_demo/`

Mỗi lần chạy cần một thư mục đầu ra mới. Ví dụ chạy lại Random Split:

```console
python android-drift/src/baselines/random_split.py --config android-drift/configs/splits/random_demo.json --output android-drift/data/splits/random_demo_repeat
```

Hai lần chạy có cùng dữ liệu và cấu hình sẽ tạo các manifest có cùng checksum.
Mỗi thư mục đầu ra có `checksums.json` và `summary.json` để đối chiếu kết quả,
dữ liệu đầu vào và cấu hình đã sử dụng.

## Chạy trực tiếp trên D1 và D2 dạng NPZ

Từ thư mục gốc, chạy các lệnh sau khi đã tải đủ các file NPZ qua Git LFS.
Các lệnh dùng seed 42 cho Random Split và năm đầu cho Temporal Split.

```console
python -m pip install -r android-drift/requirements.txt
python android-drift/src/baselines/random_split.py --input android-drift/data/gen_apigraph_drebin --output android-drift/data/splits/D1_s42/random --seed 42
python android-drift/src/preprocessing/temporal_split.py --input android-drift/data/gen_apigraph_drebin --output android-drift/data/splits/D1_s42/temporal --train-start 2012-01 --train-end 2012-12 --test-end 2018-12
python android-drift/src/baselines/random_split.py --input android-drift/data/gen_androzoo_drebin --output android-drift/data/splits/D2_s42/random --seed 42
python android-drift/src/preprocessing/temporal_split.py --input android-drift/data/gen_androzoo_drebin --output android-drift/data/splits/D2_s42/temporal --train-start 2019-01 --train-end 2019-12 --test-end 2021-12
```

Mặc định giữ tất cả các dòng. Để đánh giá riêng ảnh hưởng của vector lặp,
thêm `--deduplicate-vectors` vào **cả hai lệnh của cùng dataset** và chọn
thư mục đầu ra mới. Xem [quy tắc lọc và giới hạn](android-drift/docs/DATA_SPLITTING.md#npz).

## Chạy với metadata CSV

Chuẩn bị CSV UTF-8 có các cột `sample_id,label,timestamp` hoặc
`sample_id,label,month`. Nhãn `0` là Benign, `1` là Malware;
thời gian dùng `YYYY-MM`, `YYYY-MM-DD` hoặc ISO datetime.
Chưa cần vector đặc trưng. ID của các ứng dụng phải duy nhất.

Đặt metadata D2 tại `android-drift/data/private/metadata_d2.csv`, sau đó chạy:

```console
python android-drift/src/baselines/random_split.py --config android-drift/configs/splits/random_d2.template.json
python android-drift/src/preprocessing/temporal_split.py --config android-drift/configs/splits/temporal_d2.template.json
```

Random Split trong template dùng train 80%, test 20%, seed 42.
Temporal Split D2 huấn luyện bằng năm 2019, chia test từng tháng của 2020–2021.
Chỉnh các giá trị trong JSON theo giao thức nhóm đã thống nhất.
Đường dẫn trong JSON tính từ thư mục chứa JSON;
tham số `--input` và `--output` trên dòng lệnh tính từ thư mục terminal hiện tại.

Xem [hướng dẫn bộ chia, định dạng dữ liệu và cách tái lập](android-drift/docs/DATA_SPLITTING.md).
Xem [hướng dẫn hệ thống thực nghiệm](android-drift/README.md) cho phần huấn luyện và đánh giá.
