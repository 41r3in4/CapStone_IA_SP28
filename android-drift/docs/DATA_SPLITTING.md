# Bộ chia dữ liệu cho Review 1

## 1. Chạy từ một bản clone mới

Yêu cầu Python 3.11+. Ví dụ CSV chỉ dùng thư viện chuẩn và chạy offline.
Các lệnh dưới đây chạy tại **thư mục gốc repository**, nơi chứa thư mục `android-drift`.

```console
python android-drift/src/baselines/random_split.py --config android-drift/configs/splits/random_demo.json
python android-drift/src/preprocessing/temporal_split.py --config android-drift/configs/splits/temporal_demo.json
```

Windows có thể thay `python` bằng `py -3.11`; Linux/macOS có thể dùng `python3`.
Không cần cài thư viện của phần huấn luyện. Giữ nguyên cấu trúc `src/` để bộ chia theo thời gian tìm được các hàm dùng chung.

Đường dẫn `input`/`output` trong JSON được tính từ **thư mục chứa JSON**.
Đường dẫn truyền trực tiếp trên dòng lệnh được tính từ thư mục terminal hiện tại.
Tham số dòng lệnh ghi đè giá trị trong JSON. Khóa JSON dùng dấu gạch dưới,
ví dụ `test_size`, tương ứng với `--test-size` trên dòng lệnh.

Để chạy lại, chọn thư mục đầu ra mới:

```console
python android-drift/src/preprocessing/temporal_split.py --config android-drift/configs/splits/temporal_demo.json --output android-drift/data/splits/temporal_demo_repeat
```

## 2. Hợp đồng dữ liệu với thành viên phụ trách dữ liệu

CSV UTF-8 hoặc UTF-8 BOM, dấu phân cách là dấu phẩy, một hàng cho mỗi ứng dụng.

| Trường | Yêu cầu |
|---|---|
| `sample_id` | Chuỗi không rỗng, duy nhất trong dataset được chọn |
| `label` | `0` = Benign; `1` = Malware |
| `timestamp` hoặc `month` | `YYYY-MM`, `YYYY-MM-DD` hoặc ISO datetime; dùng tháng theo ngày nguồn, không tự chuyển múi giờ |
| `sha256` | Tùy chọn; nếu có giá trị phải là SHA-256 hợp lệ và không trùng |
| `dataset` | Tùy chọn; nếu có nhiều dataset phải chọn bằng `--dataset` |

Nếu có cả `timestamp` và `month`, hai trường phải cùng tháng.
Vector `features` không bắt buộc. Nếu cột có tên khác, dùng
`--id-column`, `--label-column`, `--time-column`.

Metadata phải giữ nguyên thứ tự dòng tương ứng với ma trận đặc trưng.
`source_row_index` trong manifest là chỉ số **bắt đầu từ 0**, không tính header;
giá trị này trỏ về CSV nguồn trước khi lọc `--dataset`.
Khi thứ tự dữ liệu thay đổi, dùng ID để nối lại với đặc trưng và tạo lại manifest.

Bộ chia từ chối ID trùng, hash trùng, nhãn sai và ngày không hợp lệ.
Chất lượng timestamp, nhãn và mẫu trùng vector cần được kiểm tra ở bước chuẩn bị dữ liệu.

## 3. Random Split

Chia riêng từng dataset, phân tầng theo nhãn. `test_size` và `validation_size`
đều là tỷ lệ trên **toàn bộ mẫu được chọn**; train nhận phần còn lại.
Tỷ lệ 80/20 trong template chỉ là cấu hình ví dụ, cần chốt cho thực nghiệm.

Với mỗi lớp, mẫu được xếp theo SHA-256 của chuỗi UTF-8
`seed + NUL + label + NUL + sample_id` trước khi phân bổ.
Từ phiên bản 1.1.0, thuật toán `sha256-seed-label-id-v2` làm tròn kích thước
từng tập trên tổng số mẫu, ưu tiên phần dư lớn, rồi phân bổ hai lớp theo tỷ lệ gốc.
Mỗi tập được yêu cầu đều có ít nhất một mẫu mỗi lớp. Tỷ lệ thực tế có thể
khác cấu hình với tập nhỏ. Xem `split_report.csv`. Ví dụ 144 mẫu với tỷ lệ
70/10/20 cho 101 train, 14 validation, 29 test. Phiên bản 1.0.0 làm tròn riêng
từng lớp nên có thể cho danh sách ID khác dù cùng seed.

Tách validation để chọn siêu tham số; chỉ fit vocabulary, scaler và feature selection
trên ID trong `train.csv`. Dữ liệu các năm có thể xen kẽ giữa train/test.

## 4. Temporal Split

| Dataset | Training ban đầu | Test theo tháng |
|---|---|---|
| D1 | 01–12/2012 | 01/2013–12/2018 |
| D2 | 01–12/2019 | 01/2020–12/2021 |

Script yêu cầu dữ liệu đầu vào nằm trong khoảng thí nghiệm được cấu hình.
Mặc định không bỏ tháng thiếu và không điều chỉnh tỷ lệ lớp của test.
`--allow-missing-months` giữ tháng test thiếu dưới dạng CSV rỗng và ghi cảnh báo.
Lịch sáu tháng vẫn tính theo tháng lịch. `observed_test_months` đếm số tháng
thực sự có mẫu. Nếu toàn bộ giai đoạn test trống, chương trình dừng.
Nhóm cần xác định cách tính AUT khi có khoảng trống.

Tùy chọn `validation_months` và `calibration_months` giữ riêng các tháng cuối
của cửa sổ ban đầu theo thứ tự train → validation → calibration.
Các tập này phải có cả hai lớp và không được thêm vào training của B0/B1.
Mặc định hai giá trị bằng 0 để giữ nguyên toàn bộ năm huấn luyện ban đầu.

`plans.json` mô tả:

- **B0:** dùng `train.csv` cố định.
- **B1_monthly:** dùng `train.csv` và các tháng test đã qua.
- **B1_6monthly:** cập nhật trước tháng test thứ 1, 7, 13, 19…; giữ mô hình giữa các mốc.

`train_files` là danh sách manifest cần ghép; `refit_before_test` cho biết khi nào
cần huấn luyện lại từ đầu. Mọi đường dẫn trong plan tính từ thư mục đầu ra.
Luôn dự đoán và lưu điểm tháng t trước khi dùng nhãn tháng t cho cập nhật sau đó.
Bộ chia xuất kế hoạch; phần huấn luyện cần thực thi đúng kế hoạch này.

<a id="npz"></a>

## 5. Dùng trực tiếp thư mục Drebin NPZ

Xem [các lệnh chạy D1 và D2](../../README.md). Chế độ này dùng NumPy và
`driftlab/drebin.py`. Thư mục đầu vào cần có `family_idx.json` cùng các file
`*_selected.npz` đã tải đầy đủ. Chương trình kiểm tra số dòng, số chiều,
nhãn họ và ánh xạ `benign = 0`. Mọi họ còn lại được quy về nhãn 1.

- `sample_id` ghép tên thư mục, tên file và chỉ số dòng trong file, theo quy ước
  của `driftlab`. ID này xác định dòng dữ liệu. Nguồn NPZ không cung cấp hash APK.
- `source_row_index` là chỉ số toàn cục trước khi lọc, theo thứ tự ghép file
  trong `summary.json` tại `source_order`. Chỉ dùng chỉ số này khi ma trận đặc
  trưng được ghép cùng thứ tự. Nếu nạp một phần dữ liệu, hãy nối theo ID.
- Với năm huấn luyện gộp, `timestamp` và `month` lưu nguyên khoảng như
  `2019-01to2019-12`. Temporal Split yêu cầu khoảng này khớp toàn bộ cửa sổ
  huấn luyện ban đầu. Để tách validation hoặc calibration theo tháng trong năm
  đó, cần có metadata từng tháng. Các file test vẫn phải theo từng tháng.
- `input_sha256` của thư mục là SHA-256 của bảng hash từng file nguồn,
  gồm `family_idx.json` và các NPZ, được tuần tự hóa bằng
  `json.dumps(source_sha256, sort_keys=True).encode("utf-8")`. Giữ nguyên
  tên thư mục dữ liệu để tái tạo cùng ID. Dùng giá trị này với
  `--expected-input-sha256` khi chạy lại.

### Vector trùng và cách so sánh RQ1

Mặc định giữ mọi dòng. Tùy chọn `--deduplicate-vectors` đọc lần lượt từng
khối đặc trưng và chỉ giữ dòng đầu tiên của mỗi vector giống hệt nhau.
Thứ tự ưu tiên là kỳ quan sát rồi đến dòng trong file. Trong năm gộp,
không thể biết thứ tự thời gian của từng mẫu. Nhãn các dòng sau chỉ dùng để
đếm xung đột, không thay đổi nhãn ban đầu. Một vector giống nhau có thể
đại diện cho nhiều APK khác nhau.

Khi so sánh, dùng cùng chế độ lọc cho Random và Temporal. So sánh
`vector_deduplication.before`, `after`, `removed` và `conflicting_label_groups`
trong `summary.json`. Trên bản D1 đã rà, tỷ lệ Malware thay đổi từ 9,62%
xuống 8,29% sau lọc. Ghi rõ tỷ lệ lớp và quy mô train khi báo cáo RQ1.
Việc chia dữ liệu không xác minh được cách tác giả chọn đặc trưng từ trước.

Các lệnh này tạo danh sách mẫu và lịch B0/B1. Lệnh huấn luyện `driftlab run`
hiện dùng bộ chia riêng. Khi tích hợp, cần đọc các danh sách này hoặc đối chiếu
ID thực tế trước khi kết luận mô hình đã dùng cùng tập chia.

### Dùng metadata CSV riêng

Đặt metadata tại `android-drift/data/private/metadata_d1.csv` hoặc `metadata_d2.csv`.
Thư mục `data/private/` đã được bỏ qua bởi Git.
Các cấu hình bắt đầu có sẵn tại `configs/splits/*template.json`:

```console
python android-drift/src/baselines/random_split.py --config android-drift/configs/splits/random_d2.template.json
python android-drift/src/preprocessing/temporal_split.py --config android-drift/configs/splits/temporal_d1.template.json
python android-drift/src/preprocessing/temporal_split.py --config android-drift/configs/splits/temporal_d2.template.json
```

Tạo một cấu hình riêng, ví dụ `random_d2.local.json`, để thử nghiệm cục bộ.
Khi chốt thí nghiệm, chia sẻ cấu hình có tên ổn định và SHA-256 của metadata.
Tính hash tại thư mục gốc repository:

```console
python -c "import hashlib; from pathlib import Path; print(hashlib.sha256(Path('android-drift/data/private/metadata_d2.csv').read_bytes()).hexdigest())"
```

Điền hash đó vào `expected_input_sha256`. Script dừng nếu file khác hash.
Người tái lập cần được cung cấp đúng phiên bản metadata theo quyền truy cập dữ liệu;
clone repository cung cấp đầy đủ dữ liệu **giả lập** để kiểm tra ngay.

## 6. Đầu ra và bằng chứng tái lập

| File | Nội dung |
|---|---|
| `train.csv`, `validation.csv` | ID, nhãn, thời gian, chỉ số dòng nguồn |
| `test.csv` | Test của Random Split |
| `calibration.csv`, `test/YYYY-MM.csv` | Các tập của Temporal Split |
| `plans.json` | Lịch dữ liệu huấn luyện cho B0/B1 |
| `split_report.csv` | Số mẫu, số Benign/Malware, tỷ lệ lớp và khoảng thời gian |
| `checksums.json` | SHA-256 của manifest, report và plan |
| `summary.json` | Cấu hình thực tế, hash đầu vào, hash mã nguồn, phiên bản Python và thống kê |

Tái lập cần cùng phiên bản mã nguồn, nội dung/thứ tự metadata và cấu hình chia.
Các manifest CSV/plan/checksum dùng UTF-8 và LF để có cùng byte trên các hệ điều hành.
`summary.json` có đường dẫn máy và phiên bản Python nên có thể khác giữa hai máy.
So sánh `checksums.json` để kiểm tra các tập chia giống nhau.

Dữ liệu demo có 144 mẫu giả lập, 36 tháng; Temporal Split tạo 48 mẫu training
và 24 tập test tháng, mỗi tháng 4 mẫu.

## 7. Các file cần đưa lên GitHub

Commit hai script, bộ cấu hình, dữ liệu mẫu trong `configs/splits/`,
tài liệu, `.gitattributes` và `.gitignore`.
Kết quả cục bộ trong `data/splits/`, metadata trong `data/private/` và cấu hình
`*.local.json` được Git bỏ qua. Lưu manifest nghiên cứu đã chốt vào nơi chia sẻ
được nhóm thống nhất để người khác kiểm chứng.
