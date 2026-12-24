# BÁO CÁO DATA CLEANING, DATA LOADER & EDA

## Mốc B0 – Baseline Experiment

> Báo cáo lưu lại kết quả ở thời điểm Review 1. Xem [hướng dẫn IA04](IA04.md) để chạy mã hiện tại và tìm các tệp kết quả đã chuyển thư mục.

**Phạm vi:** Review 1

**Bài toán:** Phân loại phần mềm độc hại (Malware Detection)

**File thực nghiệm:** `run_experiment_4.py`

**Mô hình:** MLP và Linear SVM


---

## Mục lục

- [1. Tổng quan dữ liệu](#1-tổng-quan-dữ-liệu)
- [2. Data Cleaning – Làm sạch dữ liệu](#2-data-cleaning--làm-sạch-dữ-liệu)
- [3. Data Loader – Nạp dữ liệu và tối ưu bộ nhớ](#3-data-loader--nạp-dữ-liệu-và-tối-ưu-bộ-nhớ)
- [4. EDA – Khám phá dữ liệu](#4-eda--khám-phá-dữ-liệu)
- [5. Kết quả thực nghiệm Baseline B0](#5-kết-quả-thực-nghiệm-baseline-b0)
- [6. Phân tích và nhận xét kết quả](#6-phân-tích-và-nhận-xét-kết-quả)
- [7. Các vấn đề cần lưu ý và đề xuất cải tiến](#7-các-vấn-đề-cần-lưu-ý-và-đề-xuất-cải-tiến)
- [8. Kết luận](#8-kết-luận)
- [9. Tài liệu và nguồn dữ liệu thực nghiệm](#9-tài-liệu-và-nguồn-dữ-liệu-thực-nghiệm)

---

# 1. Tổng quan dữ liệu

## 1.1. Mục tiêu

Giai đoạn B0 được thực hiện nhằm xây dựng đường cơ sở (Baseline) cho bài toán phát hiện phần mềm độc hại trên Android, đồng thời đánh giá khả năng duy trì hiệu năng của các mô hình học máy theo thời gian.

Các mục tiêu chính bao gồm:

- Làm sạch và chuẩn hóa dữ liệu đầu vào.
- Loại bỏ các bản ghi trùng lặp.
- Xây dựng cơ chế nạp dữ liệu tự động từ các file `.npz`.
- Tối ưu hóa việc sử dụng bộ nhớ RAM.
- Khám phá đặc điểm phân phối dữ liệu.
- Đánh giá mức độ mất cân bằng lớp.
- So sánh kết quả đánh giá ngẫu nhiên (Random Split) và đánh giá theo thời gian (Temporal Split).
- Xây dựng kết quả đối chứng cho các phương pháp cải tiến tại mốc B1.

## 1.2. Bộ dữ liệu sử dụng

Hai bộ dữ liệu được sử dụng trong quá trình thực nghiệm.

| Thuộc tính | Dataset D1 | Dataset D2 |
|---|---|---|
| Tên bộ dữ liệu | APIGraph-Drebin | AndroZoo-Drebin |
| Đường dẫn | `data/gen_apigraph_drebin` | `data/gen_androzoo_drebin` |
| Định dạng | `.npz` | `.npz` |
| Số lượng file | 73 | 25 |
| Khoảng thời gian | 2012-01 đến 2018-12 | 2019-01 đến 2021-12 |
| Số mẫu ban đầu | 320.315 | 100.054 |
| Số chiều đặc trưng | 1.159 | 16.978 |
| Số lớp | 2 | 2 |

## 1.3. Quy ước nhãn

Bài toán được xây dựng dưới dạng phân loại nhị phân (Binary Classification).

| Nhãn | Tên lớp | Ý nghĩa |
|---:|---|---|
| 0 | Benign | Ứng dụng lành tính |
| 1 | Malware | Ứng dụng độc hại |

---

# 2. Data Cleaning – Làm sạch dữ liệu

## 2.1. Chuẩn hóa nhãn nhị phân

**Hàm thực hiện:** `_to_binary_labels()`

Dữ liệu đầu vào có thể chứa các giá trị nhãn với kiểu dữ liệu hoặc quy ước khác nhau. Để đảm bảo tính nhất quán giữa các bộ dữ liệu, toàn bộ nhãn được chuyển về dạng nhị phân với kiểu dữ liệu `np.int8`.

Logic chuyển đổi:

```python
y_binary = (y_arr > 0).astype(np.int8)
```

Quy tắc chuyển đổi:

| Giá trị nhãn ban đầu | Nhãn sau chuẩn hóa | Phân loại |
|---|---:|---|
| `y > 0` | 1 | Malware |
| `y <= 0` | 0 | Benign |

### Mục đích

- Đồng nhất cấu trúc nhãn giữa các file dữ liệu.
- Đảm bảo tính tương thích với các mô hình phân loại nhị phân.
- Giảm dung lượng bộ nhớ lưu trữ nhãn.
- Hạn chế sai lệch trong quá trình tính toán các chỉ số đánh giá.

---

## 2.2. Kiểm tra và đồng nhất cấu trúc ma trận đặc trưng

**Hàm thực hiện:** `_extract_matrix()`

Các file `.npz` có thể lưu trữ ma trận đặc trưng dưới nhiều định dạng khác nhau, bao gồm:

- Ma trận dày (Dense Matrix).
- Ma trận thưa (Sparse Matrix).
- Object chứa Sparse Matrix.
- Vector một chiều (1D Array).

Hàm `_extract_matrix()` thực hiện việc chuẩn hóa các định dạng trên về ma trận hai chiều có kiểu dữ liệu `np.float32`.

### Các bước xử lý

1. Kiểm tra định dạng của ma trận đầu vào.
2. Chuyển ma trận thưa sang ma trận dày nếu cần thiết.
3. Chuyển kiểu dữ liệu sang `np.float32`.
4. Chuyển vector một chiều thành ma trận hai chiều.
5. Kiểm tra tính nhất quán về số lượng đặc trưng giữa các file.

Logic minh họa:

```python
if scipy.sparse.issparse(X):
    X = X.toarray()

X = np.asarray(X, dtype=np.float32)

if X.ndim == 1:
    X = X.reshape(-1, 1)
```

Kiểm tra số chiều đặc trưng:

```python
if X.shape[1] != num_cols:
    raise ValueError("Inconsistent feature dimensions")
```

### Kết quả

| Bộ dữ liệu | Số chiều đặc trưng | Kiểu dữ liệu |
|---|---:|---|
| D1 | 1.159 | `np.float32` |
| D2 | 16.978 | `np.float32` |

### Mục đích

- Đảm bảo các mẫu trong cùng bộ dữ liệu có cấu trúc thống nhất.
- Tránh lỗi kích thước ma trận khi gộp dữ liệu.
- Đảm bảo khả năng tương thích với các mô hình học máy.
- Giảm dung lượng bộ nhớ so với việc sử dụng `float64`.

---

## 2.3. Loại bỏ dữ liệu trùng lặp (Deduplication)

**Hàm thực hiện:** `_deduplicate_samples()`

Sau khi gộp dữ liệu từ các file `.npz`, hệ thống tiến hành kiểm tra và loại bỏ các bản ghi trùng lặp trên toàn bộ bộ dữ liệu.

### 2.3.1. Phương pháp thực hiện

Mỗi mẫu dữ liệu được xác định thông qua hai thành phần:

- Giá trị băm BLAKE2b của vector đặc trưng.
- Nhãn phân loại tương ứng.

Khóa nhận diện của mẫu thứ `i` được biểu diễn như sau:

```python
key = (
    hashlib.blake2b(
        X[i].tobytes(),
        digest_size=16
    ).digest(),
    int(y[i])
)
```

Mỗi giá trị băm có độ dài 16 byte, tương đương 128 bit.

Logic khử trùng lặp minh họa:

```python
import hashlib

seen = set()
keep_indices = []

for i in range(len(X)):
    key = (
        hashlib.blake2b(
            X[i].tobytes(),
            digest_size=16
        ).digest(),
        int(y[i])
    )

    if key not in seen:
        seen.add(key)
        keep_indices.append(i)
```

Hệ thống chỉ giữ lại lần xuất hiện đầu tiên của mỗi cặp đặc trưng và nhãn.

> **Lưu ý:** Hai mẫu có cùng vector đặc trưng nhưng khác nhãn vẫn được giữ lại vì khóa khử trùng lặp bao gồm cả đặc trưng và nhãn.

---

### 2.3.2. Kết quả khử trùng lặp trên D1

**Dataset:** `data/gen_apigraph_drebin`

| Chỉ tiêu | Giá trị |
|---|---:|
| Số mẫu ban đầu | 320.315 |
| Số mẫu bị loại bỏ | 159.104 |
| Số mẫu còn lại | **161.211** |
| Tỷ lệ giữ lại | **50,33%** |
| Tỷ lệ loại bỏ | 49,67% |
| Số mẫu Malware | 13.396 |
| Số mẫu Benign | 147.815 |
| Tỷ lệ Malware | 8,31% |
| Tỷ lệ Benign | 91,69% |

Công thức tính tỷ lệ giữ lại:

$$
RetentionRate =
\frac{161211}{320315} \times 100
\approx 50.33\%
$$

Công thức tính tỷ lệ loại bỏ:

$$
RemovalRate =
\frac{159104}{320315} \times 100
\approx 49.67\%
$$

---

### 2.3.3. Kết quả khử trùng lặp trên D2

**Dataset:** `data/gen_androzoo_drebin`

| Chỉ tiêu | Giá trị |
|---|---:|
| Số mẫu ban đầu | 100.054 |
| Số mẫu bị loại bỏ | 52.100 |
| Số mẫu còn lại | **47.954** |
| Tỷ lệ giữ lại | **47,93%** |
| Tỷ lệ loại bỏ | 52,07% |
| Số mẫu Malware | 3.373 |
| Số mẫu Benign | 44.581 |
| Tỷ lệ Malware | 7,03% |
| Tỷ lệ Benign | 92,97% |

Công thức tính tỷ lệ giữ lại:

$$
RetentionRate =
\frac{47954}{100054} \times 100
\approx 47.93\%
$$

Công thức tính tỷ lệ loại bỏ:

$$
RemovalRate =
\frac{52100}{100054} \times 100
\approx 52.07\%
$$

---

### 2.3.4. Tổng hợp kết quả Data Cleaning

| Chỉ tiêu | D1 | D2 |
|---|---:|---:|
| Số mẫu ban đầu | 320.315 | 100.054 |
| Số mẫu trùng lặp | 159.104 | 52.100 |
| Số mẫu sau làm sạch | **161.211** | **47.954** |
| Tỷ lệ giữ lại | 50,33% | 47,93% |
| Tỷ lệ loại bỏ | 49,67% | 52,07% |
| Malware | 13.396 | 3.373 |
| Benign | 147.815 | 44.581 |

### Nhận xét

- Cả hai bộ dữ liệu đều tồn tại tỷ lệ trùng lặp cao, xấp xỉ 50%.
- D2 có tỷ lệ bản ghi trùng lặp cao hơn D1.
- Việc loại bỏ dữ liệu trùng lặp giúp giảm đáng kể số lượng mẫu cần xử lý.
- Quá trình khử trùng lặp giúp hạn chế nguy cơ mô hình ghi nhớ các bản ghi giống nhau.
- Cần kiểm tra thêm sự trùng lặp vector đặc trưng giữa tập huấn luyện và tập kiểm thử để đánh giá nguy cơ rò rỉ dữ liệu (Data Leakage).

---

# 3. Data Loader – Nạp dữ liệu và tối ưu bộ nhớ

## 3.1. Cơ chế nạp dữ liệu tự động

**Hàm thực hiện:** `load_npz_folder()`

Hệ thống tự động tìm kiếm và đọc toàn bộ file `.npz` trong thư mục dữ liệu.

```python
files = sorted(folder_path.glob("*.npz"))
```

Việc sắp xếp file theo tên giúp đảm bảo thứ tự đọc dữ liệu nhất quán giữa các lần chạy thực nghiệm.

### Quy trình nạp dữ liệu

```mermaid
flowchart TD
    A[Dataset Folder] --> B[Đọc danh sách file NPZ]
    B --> C[Sắp xếp tên file]
    C --> D[Nhận diện schema]
    D --> E[Trích xuất đặc trưng và nhãn]
    E --> F[Chuẩn hóa định dạng dữ liệu]
    F --> G[Kiểm tra số chiều]
    G --> H[Gộp dữ liệu]
    H --> I[Loại bỏ bản ghi trùng]
    I --> J[Sắp xếp theo thời gian]
    J --> K[Chia Train và Test]
    K --> L[Chuẩn hóa đặc trưng]
    L --> M[Huấn luyện và đánh giá]
```

---

## 3.2. Tự động nhận diện cấu trúc dữ liệu (Schema Detection)

Do các file `.npz` có thể sử dụng những tên trường khác nhau, hệ thống hỗ trợ tự động nhận diện các khóa phổ biến.

| Thành phần | Các khóa được hỗ trợ |
|---|---|
| Features | `X_train`, `X`, `x`, `features`, `feat`, `X_test` |
| Labels | `y_train`, `y`, `labels`, `label`, `y_test` |
| Months | `months`, `month`, `timestamps`, `dates`, `ym` |
| Sample IDs | `ids`, `sample_ids`, `sha256`, `hashes` |

### Mục đích

- Hỗ trợ nhiều cấu trúc file dữ liệu khác nhau.
- Giảm thao tác cấu hình thủ công.
- Tăng khả năng tái sử dụng Data Loader.
- Hạn chế lỗi do sự khác biệt trong cách đặt tên trường dữ liệu.

---

## 3.3. Chuẩn hóa thông tin thời gian

Thông tin thời gian được chuẩn hóa về định dạng:

```text
YYYY-MM
```

Ví dụ:

| Dữ liệu đầu vào | Sau chuẩn hóa |
|---|---|
| `2019-01-15` | `2019-01` |
| `2020-12-25` | `2020-12` |
| `2021-09-01` | `2021-09` |

Logic xử lý:

```python
month = str(timestamp)[:7]
```

Trong trường hợp file dữ liệu không chứa thông tin thời gian, hệ thống thực hiện suy luận tháng từ tên file.

Việc chuẩn hóa thời gian giúp hệ thống có thể:

- Nhóm các mẫu theo từng tháng.
- Sắp xếp dữ liệu theo trình tự thời gian.
- Thực hiện Temporal Split.
- Đánh giá hiệu năng mô hình theo từng tháng.
- Phục vụ việc phân tích Concept Drift.

---

## 3.4. Sắp xếp dữ liệu theo thời gian

Sau khi hoàn thành bước khử trùng lặp, toàn bộ dữ liệu được sắp xếp theo tháng bằng thuật toán sắp xếp ổn định Merge Sort.

```python
order = np.argsort(months, kind="mergesort")

X = X[order]
y = y[order]
months = months[order]
```

### Lý do sử dụng Merge Sort

- Đảm bảo tính ổn định của thứ tự sắp xếp.
- Giữ nguyên thứ tự tương đối của các mẫu thuộc cùng một tháng.
- Đảm bảo tính nhất quán trong quá trình thực nghiệm.

---

## 3.5. Chia dữ liệu theo thời gian (Temporal Split)

Tham số cấu hình:

```python
train_months_count = 12
```

Hệ thống sử dụng 12 tháng có dữ liệu đầu tiên để huấn luyện mô hình. Các tháng còn lại được sử dụng để kiểm thử.

Logic minh họa:

```python
unique_months = np.unique(months)

train_months = unique_months[:12]
test_months = unique_months[12:]

train_mask = np.isin(months, train_months)
test_mask = np.isin(months, test_months)
```

### 3.5.1. Phân chia dữ liệu D1

| Thành phần | Giá trị |
|---|---|
| Tổng số tháng có dữ liệu | 73 |
| Số tháng huấn luyện | 12 |
| Khoảng thời gian huấn luyện | 2012-01 đến 2013-11 |
| Số tháng kiểm thử | 61 |
| Khoảng thời gian kiểm thử | 2013-12 đến 2018-12 |

```text
2012-01              2013-11  2013-12                   2018-12
   |--------------------|        |--------------------------|
       TRAIN SET                       TEST SET
    12 tháng dữ liệu                61 tháng dữ liệu
```

### 3.5.2. Phân chia dữ liệu D2

| Thành phần | Giá trị |
|---|---|
| Tổng số tháng có dữ liệu | 25 |
| Số tháng huấn luyện | 12 |
| Khoảng thời gian huấn luyện | 2019-01 đến 2020-11 |
| Số tháng kiểm thử | 13 |
| Khoảng thời gian kiểm thử | 2020-12 đến 2021-12 |

```text
2019-01              2020-11  2020-12                  2021-12
   |--------------------|        |-------------------------|
       TRAIN SET                       TEST SET
    12 tháng dữ liệu                13 tháng dữ liệu
```

> **Lưu ý quan trọng:** 12 tháng huấn luyện là 12 giá trị tháng phân biệt xuất hiện trong dữ liệu. Khoảng thời gian từ 2012-01 đến 2013-11 và từ 2019-01 đến 2020-11 đều trải dài 23 tháng theo lịch. Cần đối chiếu danh sách `unique_months` để xác định chính xác các tháng không có dữ liệu.

### 3.5.3. Ý nghĩa của Temporal Split

Phương pháp chia dữ liệu theo thời gian giúp mô phỏng điều kiện triển khai thực tế, trong đó mô hình được huấn luyện trên dữ liệu quá khứ và dự đoán các ứng dụng xuất hiện trong tương lai.

Phương pháp này hỗ trợ:

- Đánh giá khả năng tổng quát hóa theo thời gian.
- Hạn chế việc sử dụng dữ liệu tương lai trong quá trình huấn luyện.
- Quan sát sự suy giảm hiệu năng của mô hình.
- Phân tích ảnh hưởng tiềm tàng của Concept Drift.
- Đánh giá mức độ ổn định của mô hình khi triển khai dài hạn.

---

## 3.6. Tối ưu hóa bộ nhớ bằng Memory Mapping

**Hàm thực hiện:** `_to_memmap()`

Do dữ liệu có số lượng mẫu và số chiều đặc trưng lớn, việc lưu trữ toàn bộ ma trận đặc trưng trong RAM có thể gây ra tình trạng thiếu bộ nhớ (Out of Memory).

Đặc biệt, D2 có tới 16.978 chiều đặc trưng.

### 3.6.1. Ước lượng dung lượng ma trận

Đối với ma trận có kiểu dữ liệu `float32`, mỗi phần tử chiếm 4 byte.

Công thức tính dung lượng:

$$
Memory = N \times D \times 4
$$

Trong đó:

- $N$ là số lượng mẫu.
- $D$ là số chiều đặc trưng.
- 4 là số byte của một phần tử `float32`.

| Bộ dữ liệu | Số mẫu sau lọc | Số chiều | Dung lượng ma trận đặc ước tính |
|---|---:|---:|---:|
| D1 | 161.211 | 1.159 | 0,75 GB |
| D2 | 47.954 | 16.978 | 3,26 GB |

Các giá trị trên được tính theo GB thập phân và chưa bao gồm biến tạm, bản sao dữ liệu, nhãn, tham số mô hình hoặc bộ nhớ phục vụ huấn luyện.

### 3.6.2. Giải pháp Memory Mapping

Hệ thống sử dụng `np.memmap` để ánh xạ ma trận đặc trưng vào file trên ổ đĩa.

Tên file tạm:

```text
_tmp_X_matrix.dat
```

Logic minh họa:

```python
X_memmap = np.memmap(
    "_tmp_X_matrix.dat",
    dtype=np.float32,
    mode="w+",
    shape=X.shape
)

X_memmap[:] = X
X_memmap.flush()
```

File tạm được xử lý xóa trong khối `finally` sau khi hoàn thành quá trình thực nghiệm.

### Lợi ích

- Giảm áp lực sử dụng RAM trong quá trình xử lý dữ liệu.
- Hỗ trợ làm việc với ma trận có kích thước lớn.
- Cho phép truy cập dữ liệu theo từng phần.
- Hạn chế nguy cơ xảy ra lỗi Out of Memory.

> Memory Mapping vẫn có thể phát sinh chi phí đọc, ghi ổ đĩa và không loại bỏ hoàn toàn nguy cơ thiếu RAM khi chương trình tạo các bản sao ma trận lớn.

---

## 3.7. Chuẩn hóa đặc trưng theo từng khối (Chunked Scaling)

**Các hàm thực hiện:**

- `fit_scaler_chunked()`
- `apply_scaler_chunked()`

Tham số cấu hình:

```python
chunk_size = 1024
```

Dữ liệu được xử lý theo từng khối gồm tối đa 1.024 mẫu.

### 3.7.1. Tính toán Mean và Standard Deviation

Giá trị trung bình của đặc trưng thứ $j$:

$$
\mu_j = \frac{1}{N}\sum_{i=1}^{N}x_{ij}
$$

Độ lệch chuẩn của đặc trưng thứ $j$:

$$
\sigma_j =
\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}(x_{ij}-\mu_j)^2
}
$$

### 3.7.2. Chuẩn hóa dữ liệu

Công thức chuẩn hóa Z-score:

$$
z_{ij} = \frac{x_{ij}-\mu_j}{\sigma_j}
$$

Việc chuẩn hóa được thực hiện theo từng khối nhằm hạn chế việc tạo thêm ma trận có kích thước lớn trong bộ nhớ.

Logic xử lý minh họa:

```python
for start in range(0, len(X), chunk_size):
    end = min(start + chunk_size, len(X))

    chunk = X[start:end]

    # Áp dụng phép chuẩn hóa trên từng khối
```

### Nguyên tắc phòng tránh Data Leakage

Các tham số chuẩn hóa cần được tính toán trên tập huấn luyện và áp dụng lại cho tập kiểm thử.

```text
Train Data
    |
    v
Fit Scaler
    |
    +-----------> Transform Train Data
    |
    +-----------> Transform Test Data
```

Cần kiểm tra trong mã nguồn để đảm bảo:

- Mean và Standard Deviation chỉ được tính từ tập huấn luyện.
- Tập kiểm thử sử dụng lại các tham số của tập huấn luyện.
- Các đặc trưng có độ lệch chuẩn bằng 0 được xử lý an toàn.

---

## 3.8. Giải phóng bộ nhớ

Sau khi hoàn thành các bước xử lý, hệ thống thực hiện giải phóng các biến tạm bằng `del` và Garbage Collection.

```python
import gc

del temporary_variable
gc.collect()
```

Mục đích:

- Loại bỏ các đối tượng không còn được sử dụng.
- Hạn chế việc tích lũy bộ nhớ trong quá trình thực nghiệm.
- Giảm nguy cơ thiếu bộ nhớ khi xử lý nhiều bộ dữ liệu.
- Cải thiện khả năng chạy liên tục giữa các mô hình.

---

## 3.9. Tối ưu Linear SVM trên dữ liệu nhiều chiều

Đối với dữ liệu có số lượng đặc trưng và số lượng mẫu huấn luyện lớn, hệ thống sử dụng `SGDClassifier` với hàm mất mát Hinge Loss.

Điều kiện kích hoạt:

```python
if (
    model_name == "linear_svm"
    and d >= 5000
    and n_train >= 5000
):
    model = SGDClassifier(loss="hinge")
```

Dữ liệu được xử lý theo từng mini-batch dưới dạng ma trận thưa CSR.

```python
from scipy.sparse import csr_matrix

X_batch_sparse = csr_matrix(X_batch)
```

### Hinge Loss

Hàm mất mát Hinge Loss được biểu diễn như sau:

$$
L(y,f(x)) = \max(0,1-yf(x))
$$

Trong biểu thức toán học trên, nhãn được biểu diễn theo quy ước $y \in \{-1,+1\}$.

### So sánh điều kiện kích hoạt

| Điều kiện | D1 | D2 |
|---|---:|---:|
| Số chiều đặc trưng | 1.159 | 16.978 |
| `d >= 5000` | Không | Có |
| `n_train >= 5000` | Cần đối chiếu | Cần đối chiếu |
| Đủ điều kiện sử dụng nhánh SGD | Không | Phụ thuộc số mẫu train |

### Lợi ích

- Hỗ trợ huấn luyện theo từng mini-batch.
- Giảm yêu cầu bộ nhớ trong quá trình huấn luyện.
- Phù hợp với dữ liệu có số chiều lớn.
- Có khả năng mở rộng khi số lượng mẫu tăng.

> **Lưu ý:** `SGDClassifier(loss="hinge")` học một bộ phân loại tuyến tính với Hinge Loss bằng phương pháp tối ưu SGD. Kết quả có thể khác với Linear SVM sử dụng thuật toán tối ưu khác. Cần ghi nhận rõ cấu hình khi so sánh thực nghiệm.

---

# 4. EDA – Khám phá dữ liệu

## 4.1. Thống kê tổng quan

| Chỉ tiêu EDA | D1 – APIGraph-Drebin | D2 – AndroZoo-Drebin |
|---|---:|---:|
| Số file `.npz` | 73 | 25 |
| Số mẫu ban đầu | 320.315 | 100.054 |
| Số mẫu sau làm sạch | 161.211 | 47.954 |
| Số mẫu trùng lặp | 159.104 | 52.100 |
| Tỷ lệ trùng lặp | 49,67% | 52,07% |
| Số chiều đặc trưng | 1.159 | 16.978 |
| Số mẫu Malware | 13.396 | 3.373 |
| Số mẫu Benign | 147.815 | 44.581 |
| Tỷ lệ Malware | 8,31% | 7,03% |
| Tỷ lệ Benign | 91,69% | 92,97% |
| Số tháng huấn luyện | 12 | 12 |
| Số tháng kiểm thử | 61 | 13 |

---

## 4.2. Phân tích mất cân bằng lớp (Class Imbalance)

### 4.2.1. Phân phối nhãn D1

```mermaid
pie title Phân phối nhãn D1
    "Benign (91,69%)" : 147815
    "Malware (8,31%)" : 13396
```

| Lớp | Số lượng | Tỷ lệ |
|---|---:|---:|
| Benign | 147.815 | 91,69% |
| Malware | 13.396 | 8,31% |
| **Tổng cộng** | **161.211** | **100%** |

Tỷ lệ mất cân bằng:

$$
IR_{D1} =
\frac{147815}{13396}
\approx 11.03
$$

Trung bình có khoảng 11 mẫu Benign cho mỗi mẫu Malware.

---

### 4.2.2. Phân phối nhãn D2

```mermaid
pie title Phân phối nhãn D2
    "Benign (92,97%)" : 44581
    "Malware (7,03%)" : 3373
```

| Lớp | Số lượng | Tỷ lệ |
|---|---:|---:|
| Benign | 44.581 | 92,97% |
| Malware | 3.373 | 7,03% |
| **Tổng cộng** | **47.954** | **100%** |

Tỷ lệ mất cân bằng:

$$
IR_{D2} =
\frac{44581}{3373}
\approx 13.22
$$

Trung bình có khoảng 13 mẫu Benign cho mỗi mẫu Malware.

---

### 4.2.3. So sánh mức độ mất cân bằng

| Chỉ tiêu | D1 | D2 |
|---|---:|---:|
| Benign | 91,69% | 92,97% |
| Malware | 8,31% | 7,03% |
| Imbalance Ratio | 11,03:1 | 13,22:1 |

### Nhận xét

- Cả hai bộ dữ liệu đều có hiện tượng mất cân bằng lớp mạnh.
- D2 có mức độ mất cân bằng cao hơn D1.
- Mô hình có thể có xu hướng ưu tiên dự đoán lớp Benign.
- Accuracy có thể gây hiểu nhầm khi được sử dụng làm chỉ số đánh giá duy nhất.

Ví dụ, nếu một mô hình luôn dự đoán tất cả các mẫu là Benign, Accuracy trên toàn bộ dữ liệu sau lọc vẫn có thể đạt:

- D1: 91,69%.
- D2: 92,97%.

Tuy nhiên, mô hình này không phát hiện được bất kỳ mẫu Malware nào.

Do đó, F1-score của lớp Malware được sử dụng để đánh giá khả năng phát hiện mã độc, đồng thời cần xem xét thêm Precision và Recall khi phân tích chi tiết.

---

## 4.3. Phân tích số chiều đặc trưng (Feature Dimensionality)

| Thuộc tính | D1 | D2 |
|---|---:|---:|
| Số mẫu sau làm sạch | 161.211 | 47.954 |
| Số chiều đặc trưng | 1.159 | 16.978 |
| Dung lượng ma trận đặc ước tính | 0,75 GB | 3,26 GB |

Tỷ lệ số chiều đặc trưng:

$$
\frac{16978}{1159} \approx 14.65
$$

D2 có số chiều đặc trưng lớn gấp khoảng 14,65 lần D1.

### Nhận xét

Mặc dù D2 có số lượng mẫu ít hơn D1, số chiều đặc trưng của D2 lớn hơn đáng kể.

Điều này có thể dẫn đến:

- Tăng chi phí tính toán.
- Tăng thời gian huấn luyện mô hình.
- Tăng yêu cầu bộ nhớ RAM.
- Tăng nguy cơ Overfitting.
- Gia tăng độ phức tạp của bài toán tối ưu.
- Yêu cầu các phương pháp xử lý dữ liệu nhiều chiều hiệu quả hơn.

Các yếu tố trên là những giả thuyết cần được kiểm chứng thông qua thực nghiệm bổ sung.

---

## 4.4. Phân tích phân phối dữ liệu theo thời gian

### Dataset D1

- Khoảng thời gian dữ liệu từ tháng 01/2012 đến tháng 12/2018.
- Có 12 tháng dữ liệu huấn luyện.
- Có 61 tháng dữ liệu kiểm thử.
- Thời gian kiểm thử kéo dài hơn 5 năm.

D1 phù hợp để nghiên cứu sự suy giảm hiệu năng dài hạn của mô hình phát hiện mã độc.

### Dataset D2

- Khoảng thời gian dữ liệu từ tháng 01/2019 đến tháng 12/2021.
- Có 12 tháng dữ liệu huấn luyện.
- Có 13 tháng dữ liệu kiểm thử.
- Số lượng mẫu giữa các tháng có sự biến động lớn.

Một số thống kê được ghi nhận từ log thực nghiệm:

| Tháng | Số lượng mẫu | F1-score MLP |
|---|---:|---:|
| 2021-01 | 1.787 | — |
| 2021-02 | 204 | — |
| 2021-09 | 1.130 | 0.3947 |
| 2021-11 | — | 0.3226 |

Dấu `—` biểu thị thông tin chưa được cung cấp trong phần số liệu tổng hợp.

### Nhận xét

Số lượng mẫu trong tháng 01/2021 lớn gấp khoảng 8,76 lần tháng 02/2021.

$$
\frac{1787}{204} \approx 8.76
$$

Sự biến động số lượng mẫu theo tháng có thể ảnh hưởng đến:

- Độ ổn định của F1-score.
- Độ tin cậy của kết quả đánh giá theo tháng.
- Khả năng so sánh hiệu năng giữa các thời điểm.
- Mức độ ảnh hưởng của các dự đoán sai.

Đặc biệt, đối với các tháng có ít mẫu Malware, chỉ một số ít dự đoán sai cũng có thể làm thay đổi đáng kể F1-score.

---

# 5. Kết quả thực nghiệm Baseline B0

## 5.1. Mô hình sử dụng

Hai mô hình được sử dụng để xây dựng kết quả Baseline.

| Mô hình | Tên đầy đủ | Đặc điểm |
|---|---|---|
| MLP | Multi-Layer Perceptron | Mạng nơ-ron truyền thẳng nhiều lớp |
| Linear SVM | Linear Support Vector Machine | Bộ phân loại tuyến tính dựa trên biên phân tách |

---

## 5.2. Phương pháp đánh giá

### 5.2.1. Random Split

Dữ liệu được phân chia ngẫu nhiên thành tập huấn luyện và tập kiểm thử.

Phương pháp này được sử dụng để đánh giá khả năng phân loại của mô hình khi dữ liệu huấn luyện và kiểm thử có thể chứa các mẫu thuộc cùng giai đoạn thời gian.

### 5.2.2. Temporal Split

Dữ liệu được phân chia theo thứ tự thời gian.

Mô hình được huấn luyện trên 12 tháng dữ liệu đầu tiên và đánh giá trên từng tháng tiếp theo.

Phương pháp này hỗ trợ đánh giá khả năng duy trì hiệu năng khi dữ liệu thay đổi theo thời gian.

---

## 5.3. Các chỉ số đánh giá

### 5.3.1. Precision

Precision thể hiện tỷ lệ mẫu Malware thực sự trong tổng số mẫu được mô hình dự đoán là Malware.

$$
Precision = \frac{TP}{TP+FP}
$$

### 5.3.2. Recall

Recall thể hiện tỷ lệ mẫu Malware được phát hiện chính xác trong tổng số mẫu Malware thực tế.

$$
Recall = \frac{TP}{TP+FN}
$$

### 5.3.3. F1-score

F1-score là trung bình điều hòa giữa Precision và Recall.

$$
F1 =
2 \times
\frac{Precision \times Recall}
{Precision + Recall}
$$

Công thức tương đương:

$$
F1 = \frac{2TP}{2TP+FP+FN}
$$

Trong đó:

| Ký hiệu | Ý nghĩa |
|---|---|
| TP | Malware được dự đoán đúng là Malware |
| TN | Benign được dự đoán đúng là Benign |
| FP | Benign bị dự đoán nhầm là Malware |
| FN | Malware bị dự đoán nhầm là Benign |

Trong chương trình:

```python
from sklearn.metrics import f1_score

score = f1_score(
    y_true,
    y_pred,
    zero_division=0
)
```

Tham số `zero_division=0` giúp xử lý trường hợp chỉ số không xác định bằng cách trả về giá trị 0.

---

### 5.3.4. AUT(F1) – Area Under Time

AUT (Area Under Time) là chỉ số tổng hợp hiệu năng của mô hình trong suốt khoảng thời gian kiểm thử.

AUT(F1) được sử dụng để đánh giá mức độ duy trì hiệu năng F1-score theo thời gian.

Với các mốc thời gian cách đều nhau, công thức AUT chuẩn hóa theo quy tắc hình thang thường được biểu diễn như sau:

$$
AUT(F1) =
\frac{1}{T-1}
\sum_{t=1}^{T-1}
\frac{F1_t + F1_{t+1}}{2}
$$

Trong đó:

- $T$ là số mốc thời gian kiểm thử.
- $F1_t$ là F1-score tại tháng thứ $t$.
- $F1_{t+1}$ là F1-score tại tháng tiếp theo.

### Ý nghĩa

- AUT(F1) càng cao, hiệu năng tổng hợp của mô hình trong giai đoạn kiểm thử càng tốt.
- AUT(F1) thấp cho thấy mô hình có hiệu năng thấp tại một phần hoặc phần lớn giai đoạn kiểm thử.
- AUT(F1) cần được phân tích cùng đường biểu diễn F1-score theo tháng để đánh giá mức độ ổn định và xu hướng suy giảm.

> Công thức trên trình bày cách tính AUT phổ biến với các mốc cách đều. Khi báo cáo thực nghiệm chính thức, cần đối chiếu với hàm tính AUT trong `run_experiment_4.py` và giữ nguyên cách tính đã sử dụng tại B0.

---

## 5.4. Kết quả thực nghiệm trên D1

**Dataset:** `data/gen_apigraph_drebin`

| Mô hình | Random F1 | Temporal AUT(F1) | Thời gian huấn luyện |
|---|---:|---:|---:|
| MLP | **0.9002** | **0.7149** | 10,26 giây |
| Linear SVM | 0.8733 | 0.6935 | 21,26 giây |

### Nhận xét

- MLP đạt kết quả cao hơn Linear SVM trong cả hai phương pháp đánh giá.
- MLP đạt Random F1 bằng 0.9002.
- MLP đạt Temporal AUT(F1) bằng 0.7149.
- Linear SVM đạt Temporal AUT(F1) bằng 0.6935.
- Cả hai mô hình đều có giá trị AUT(F1) thấp hơn Random F1.
- MLP có thời gian huấn luyện được ghi nhận thấp hơn Linear SVM trên D1.

Chênh lệch AUT(F1) giữa hai mô hình:

$$
0.7149 - 0.6935 = 0.0214
$$

---

## 5.5. Kết quả thực nghiệm trên D2

**Dataset:** `data/gen_androzoo_drebin`

| Mô hình | Random F1 | Temporal AUT(F1) | Thời gian huấn luyện |
|---|---:|---:|---:|
| MLP | **0.8735** | **0.5988** | 154,15 / 169,92 giây |
| Linear SVM | 0.7240 | 0.1618 | 206,22 giây |

> Hai giá trị thời gian huấn luyện của MLP được giữ nguyên theo số liệu thực nghiệm đã cung cấp. Cần đối chiếu log để xác định từng giá trị tương ứng với lần chạy hoặc cấu hình nào.

### Nhận xét

- MLP tiếp tục đạt kết quả cao hơn Linear SVM.
- MLP đạt Random F1 bằng 0.8735 và Temporal AUT(F1) bằng 0.5988.
- Linear SVM có sự chênh lệch lớn giữa Random F1 và Temporal AUT(F1).
- Linear SVM chỉ đạt AUT(F1) bằng 0.1618.
- Thời gian huấn luyện trên D2 cao hơn đáng kể so với D1.

Chênh lệch AUT(F1) giữa hai mô hình:

$$
0.5988 - 0.1618 = 0.4370
$$

---

## 5.6. Tổng hợp kết quả Baseline B0

| Dataset | Mô hình | Random F1 | Temporal AUT(F1) | Chênh lệch tuyệt đối |
|---|---|---:|---:|---:|
| D1 | MLP | 0.9002 | 0.7149 | 0.1853 |
| D1 | Linear SVM | 0.8733 | 0.6935 | 0.1798 |
| D2 | MLP | 0.8735 | 0.5988 | 0.2747 |
| D2 | Linear SVM | 0.7240 | 0.1618 | 0.5622 |

Công thức tính chênh lệch:

$$
\Delta = F1_{Random} - AUT(F1)_{Temporal}
$$

### So sánh theo phần trăm

| Dataset | Mô hình | Random F1 | Temporal AUT(F1) | Chênh lệch tương đối |
|---|---|---:|---:|---:|
| D1 | MLP | 90,02% | 71,49% | 20,58% |
| D1 | Linear SVM | 87,33% | 69,35% | 20,59% |
| D2 | MLP | 87,35% | 59,88% | 31,45% |
| D2 | Linear SVM | 72,40% | 16,18% | 77,65% |

Công thức tính:

$$
RelativeGap =
\frac{F1_{Random}-AUT(F1)_{Temporal}}
{F1_{Random}} \times 100\%
$$

> **Lưu ý:** Random F1 và Temporal AUT(F1) được tính theo hai phương pháp đánh giá khác nhau. Các giá trị chênh lệch trên mang tính mô tả, không trực tiếp biểu thị tỷ lệ suy giảm F1 từ tháng đầu tiên đến tháng cuối cùng.

---

# 6. Phân tích và nhận xét kết quả

## 6.1. Ảnh hưởng của Class Imbalance

Qua quá trình EDA, cả hai bộ dữ liệu đều có tỷ lệ Malware thấp hơn 10%.

| Dataset | Malware | Benign |
|---|---:|---:|
| D1 | 8,31% | 91,69% |
| D2 | 7,03% | 92,97% |

Sự mất cân bằng lớp có thể khiến mô hình:

- Ưu tiên dự đoán lớp chiếm đa số.
- Bỏ sót các mẫu Malware.
- Có Recall thấp đối với lớp Malware.
- Có F1-score biến động mạnh tại các tháng ít mẫu dương tính.
- Đạt Accuracy cao dù khả năng phát hiện Malware còn hạn chế.

Do đó, việc sử dụng F1-score và AUT(F1) có ý nghĩa quan trọng trong đánh giá mô hình phát hiện mã độc.

---

## 6.2. Ảnh hưởng của Temporal Distribution Shift

Kết quả thực nghiệm cho thấy các mô hình đều có giá trị Temporal AUT(F1) thấp hơn Random F1.

Điều này cho thấy việc đánh giá theo thời gian đặt ra thách thức lớn hơn đối với khả năng tổng quát hóa của mô hình.

Một số nguyên nhân tiềm năng bao gồm:

- Sự xuất hiện của các họ Malware mới.
- Sự thay đổi hành vi của phần mềm độc hại.
- Sự thay đổi trong phân phối đặc trưng.
- Sự thay đổi tỷ lệ Malware và Benign theo thời gian.
- Sự thay đổi của hệ sinh thái Android.
- Sự khác biệt về nguồn thu thập dữ liệu.

Các nguyên nhân trên cần được kiểm chứng bằng những phân tích thống kê và thực nghiệm bổ sung.

---

## 6.3. Phân tích Concept Drift

Concept Drift là hiện tượng mối quan hệ giữa đặc trưng đầu vào và nhãn mục tiêu thay đổi theo thời gian.

Về mặt toán học, Concept Drift có thể được biểu diễn như sau:

$$
P_t(Y|X) \neq P_{t+1}(Y|X)
$$

Ngoài Concept Drift, dữ liệu cũng có thể xuất hiện các dạng thay đổi phân phối khác.

| Loại thay đổi | Biểu diễn | Ý nghĩa |
|---|---|---|
| Covariate Shift | $P_t(X) \neq P_{t+1}(X)$ | Thay đổi phân phối đặc trưng |
| Prior Probability Shift | $P_t(Y) \neq P_{t+1}(Y)$ | Thay đổi tỷ lệ các lớp |
| Concept Drift | $P_t(Y\mid X) \neq P_{t+1}(Y\mid X)$ | Thay đổi quan hệ giữa đặc trưng và nhãn |

### Đối với D1

D1 có thời gian kiểm thử kéo dài 61 tháng, phù hợp để quan sát sự suy giảm hiệu năng dài hạn.

Theo số liệu log thực nghiệm, F1-score của các mô hình vào cuối năm 2018 dao động trong khoảng:

$$
0.2258 \text{ đến } 0.5773
$$

Kết quả này cho thấy hiệu năng tại một số tháng cuối giai đoạn kiểm thử ở mức thấp, đặt ra nhu cầu nghiên cứu thêm về sự thay đổi dữ liệu theo thời gian.

### Đối với D2

Một số kết quả của mô hình MLP được ghi nhận:

| Thời điểm | F1-score |
|---|---:|
| 2021-09 | 0.3947 |
| 2021-11 | 0.3226 |

Linear SVM chỉ đạt:

$$
AUT(F1) = 0.1618
$$

Mặc dù D2 có thời gian kiểm thử ngắn hơn D1, kết quả đánh giá theo thời gian vẫn cho thấy hiệu năng thấp, đặc biệt đối với Linear SVM.

> Sự suy giảm hiệu năng là dấu hiệu cần khảo sát về Distribution Shift và Concept Drift. Chỉ dựa vào F1-score và AUT(F1) chưa đủ để xác nhận loại drift hoặc nguyên nhân cụ thể.

---

## 6.4. So sánh khả năng duy trì hiệu năng giữa MLP và Linear SVM

| Dataset | MLP AUT(F1) | Linear SVM AUT(F1) | Mô hình tốt hơn |
|---|---:|---:|---|
| D1 | **0.7149** | 0.6935 | MLP |
| D2 | **0.5988** | 0.1618 | MLP |

### Nhận xét

MLP đạt AUT(F1) cao hơn Linear SVM trên cả hai bộ dữ liệu.

Khoảng cách giữa hai mô hình trên D2 lớn hơn đáng kể so với D1.

Một số giả thuyết có thể giải thích kết quả này:

- MLP có khả năng học các mối quan hệ phi tuyến giữa các đặc trưng.
- Linear SVM có thể gặp hạn chế khi dữ liệu không thể phân tách tốt bằng siêu phẳng tuyến tính.
- Quá trình tối ưu SGD có thể nhạy cảm với cấu hình siêu tham số.
- Sự mất cân bằng lớp có thể ảnh hưởng khác nhau đến từng mô hình.
- Các đặc trưng có thể thay đổi mức độ hữu ích theo thời gian.

Cần thực hiện thêm các thí nghiệm kiểm soát để xác định mức độ ảnh hưởng của từng yếu tố.

---

## 6.5. So sánh chi phí huấn luyện

| Dataset | MLP | Linear SVM |
|---|---:|---:|
| D1 | 10,26 giây | 21,26 giây |
| D2 | 154,15 / 169,92 giây | 206,22 giây |

D2 có số lượng mẫu nhỏ hơn D1 nhưng thời gian huấn luyện lớn hơn đáng kể.

Một yếu tố có thể đóng góp vào sự khác biệt này là số chiều đặc trưng của D2 lớn gấp khoảng 14,65 lần D1.

Ngoài số chiều đặc trưng, thời gian huấn luyện còn phụ thuộc vào:

- Số lượng mẫu huấn luyện thực tế.
- Số lượng epoch.
- Kích thước mini-batch.
- Thuật toán tối ưu.
- Điều kiện hội tụ.
- Mức độ thưa của dữ liệu.
- Cấu hình phần cứng.

---

# 7. Các vấn đề cần lưu ý và đề xuất cải tiến

## 7.1. Khử trùng lặp trước khi chia Train/Test

### Hiện trạng

Trong `run_experiment_4.py`, hàm `_deduplicate_samples()` được thực hiện trên toàn bộ dữ liệu đã gộp trước khi phân chia tập huấn luyện và tập kiểm thử.

Quy trình hiện tại:

```text
Load Dataset
      |
      v
Merge Dataset
      |
      v
Global Deduplication
      |
      v
Sort by Month
      |
      v
Train/Test Split
```

### Ưu điểm

- Loại bỏ các bản ghi trùng lặp trên toàn bộ bộ dữ liệu.
- Giảm kích thước dữ liệu cần xử lý.
- Hạn chế việc cùng một cặp đặc trưng và nhãn xuất hiện trong cả Train và Test.

### Vấn đề cần lưu ý

Khóa khử trùng lặp hiện tại có dạng:

```python
(hash(X[i]), int(y[i]))
```

Vì vậy, nếu hai mẫu có cùng vector đặc trưng nhưng khác nhãn, cả hai mẫu vẫn có thể được giữ lại.

Ngoài ra, do khử trùng lặp được thực hiện trước khi sắp xếp theo thời gian, bản ghi đầu tiên theo thứ tự nạp chưa chắc là bản ghi xuất hiện sớm nhất theo thời gian.

Việc khử trùng lặp toàn cục cũng có thể thay đổi phân phối của tập kiểm thử nếu các ứng dụng xuất hiện lặp lại qua nhiều tháng.

### Đề xuất kiểm tra

- Kiểm tra số lượng vector đặc trưng trùng giữa Train và Test.
- Kiểm tra các mẫu có cùng đặc trưng nhưng khác nhãn.
- Kiểm tra sự trùng lặp theo SHA-256 nếu có định danh mẫu.
- Kiểm tra tháng xuất hiện đầu tiên của các mẫu trùng lặp.
- Ghi nhận số lượng mẫu bị loại bỏ theo từng tháng.

Đoạn code kiểm tra minh họa:

```python
import hashlib

def feature_hash(row):
    return hashlib.blake2b(
        row.tobytes(),
        digest_size=16
    ).digest()

train_hashes = {
    feature_hash(row)
    for row in X_train
}

test_hashes = {
    feature_hash(row)
    for row in X_test
}

overlap = train_hashes.intersection(test_hashes)

print("Overlapping feature hashes:", len(overlap))
```

Nên thực hiện kiểm tra trên dữ liệu đặc trưng trước khi chuẩn hóa bằng scaler.

### Nội dung trình bày khi bảo vệ Review 1

> Trong giai đoạn tiền xử lý, nhóm thực hiện khử trùng lặp toàn cục dựa trên cặp vector đặc trưng và nhãn. Mỗi cặp chỉ được giữ lại một lần nhằm hạn chế sự lặp lại của các bản ghi trong quá trình huấn luyện và đánh giá. Nhóm cần kiểm tra bổ sung sự giao nhau của các vector đặc trưng và định danh ứng dụng giữa tập huấn luyện và tập kiểm thử để đánh giá nguy cơ rò rỉ dữ liệu.

---

## 7.2. Độ phức tạp của quá trình khử trùng lặp

### Hiện trạng

Hàm `_deduplicate_samples()` thực hiện duyệt từng mẫu bằng vòng lặp Python và tính giá trị băm BLAKE2b trên toàn bộ vector đặc trưng.

```python
for i in range(n):
    row_hash = hashlib.blake2b(
        X[i].tobytes(),
        digest_size=16
    ).digest()
```

### Độ phức tạp

Với:

- $N$ là số lượng mẫu.
- $D$ là số chiều đặc trưng.

Độ phức tạp thời gian trung bình của quá trình đọc và băm đặc trưng là:

$$
O(N \times D)
$$

Bộ nhớ bổ sung cho tập hợp các khóa băm có thể đạt:

$$
O(N)
$$

### Quy mô xử lý hiện tại

| Dataset | Số mẫu ban đầu | Số chiều |
|---|---:|---:|
| D1 | 320.315 | 1.159 |
| D2 | 100.054 | 16.978 |

### Đề xuất cải tiến

- Xử lý dữ liệu theo từng block nhỏ.
- Hạn chế tạo bản sao dữ liệu không cần thiết.
- Đánh giá khả năng xử lý song song.
- Sử dụng định danh SHA-256 để kiểm tra trùng lặp ứng dụng khi phù hợp.
- Đo thời gian xử lý và mức sử dụng RAM trước và sau tối ưu.

Việc xử lý theo block có thể cải thiện mức sử dụng bộ nhớ và hiệu năng thực tế. Cần benchmark để xác nhận mức cải thiện.

---

## 7.3. Kiểm tra nguy cơ Data Leakage trong Standardization

Các tham số như Mean và Standard Deviation cần được tính toán riêng trên tập huấn luyện.

Quy trình cần đảm bảo:

```python
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Đối với cơ chế Chunked Scaling, nguyên tắc tương tự cần được duy trì.

Không sử dụng dữ liệu kiểm thử để tính toán các tham số chuẩn hóa trong quá trình huấn luyện.

---

## 7.4. Kiểm tra các tháng thiếu dữ liệu

Khoảng thời gian của D1 và D2 cho thấy số tháng dữ liệu thực tế ít hơn số tháng theo lịch.

| Dataset | Số tháng theo lịch | Số tháng có dữ liệu | Chênh lệch |
|---|---:|---:|---:|
| D1 | 84 | 73 | 11 |
| D2 | 36 | 25 | 11 |

Cần kiểm tra:

- Danh sách đầy đủ các tháng có dữ liệu.
- Các tháng không xuất hiện trong dataset.
- Nguyên nhân thiếu tháng.
- Ảnh hưởng của tháng thiếu dữ liệu đến Temporal Split.
- Cách xử lý khoảng cách thời gian khi tính AUT(F1).

Đoạn code kiểm tra minh họa:

```python
import pandas as pd

available_months = pd.PeriodIndex(
    months,
    freq="M"
).unique().sort_values()

all_months = pd.period_range(
    start=available_months.min(),
    end=available_months.max(),
    freq="M"
)

missing_months = all_months.difference(
    available_months
)

print("Available months:", available_months)
print("Missing months:", missing_months)
```

---

## 7.5. Giữ nguyên logic tính toán Baseline B0

Các kết quả Baseline B0 được ghi nhận từ:

- `summary_3.json` đối với D1.
- `summary (1)_2.json` đối với D2.

Để đảm bảo khả năng so sánh giữa B0 và B1, cần giữ nguyên các thành phần đánh giá tương ứng:

- Công thức tính F1-score.
- Công thức tính AUT(F1).
- Cách phân chia Train/Test.
- Số tháng huấn luyện ban đầu.
- Quy tắc tiền xử lý dữ liệu.
- Quy tắc khử trùng lặp.
- Cấu hình Random Seed nếu có.
- Tập dữ liệu kiểm thử.

Nếu thay đổi quy trình tiền xử lý hoặc cách chia dữ liệu, cần chạy lại Baseline trên cùng điều kiện mới để đảm bảo tính công bằng.

### Bảng kết quả đối chứng B0

| Dataset | Mô hình | Random F1 | Temporal AUT(F1) |
|---|---|---:|---:|
| D1 | MLP | 0.9002 | 0.7149 |
| D1 | Linear SVM | 0.8733 | 0.6935 |
| D2 | MLP | 0.8735 | 0.5988 |
| D2 | Linear SVM | 0.7240 | 0.1618 |

Các giá trị này được sử dụng làm mốc đối chứng cho những thực nghiệm tiếp theo.

---

## 7.6. Định hướng cải tiến tại mốc B1

Từ kết quả EDA và Baseline B0, một số hướng nghiên cứu có thể được xem xét tại B1.

| Vấn đề | Hướng cải tiến đề xuất |
|---|---|
| Mất cân bằng lớp | Class Weight, Cost-sensitive Learning |
| Suy giảm hiệu năng theo thời gian | Incremental Learning |
| Thay đổi phân phối dữ liệu | Drift Detection |
| Mô hình lỗi thời | Periodic Retraining |
| Số chiều đặc trưng lớn | Feature Selection |
| Chi phí huấn luyện cao | Mini-batch Learning |
| Biến động dữ liệu theo tháng | Sliding Window |
| Nguy cơ rò rỉ dữ liệu | Kiểm tra giao nhau giữa Train và Test |

Các hướng cải tiến trên cần được triển khai và đánh giá bằng thực nghiệm trước khi đưa ra kết luận về hiệu quả.

---

# 8. Kết luận

## 8.1. Kết quả đạt được

Trong giai đoạn B0, quy trình xử lý dữ liệu và xây dựng Baseline đã bao gồm các thành phần:

- Chuẩn hóa nhãn phân loại nhị phân.
- Chuẩn hóa định dạng ma trận đặc trưng.
- Loại bỏ dữ liệu trùng lặp.
- Tự động nhận diện cấu trúc file `.npz`.
- Chuẩn hóa thông tin thời gian.
- Phân chia dữ liệu theo thời gian.
- Tối ưu bộ nhớ bằng Memory Mapping.
- Chuẩn hóa dữ liệu theo từng khối.
- Huấn luyện và đánh giá MLP.
- Huấn luyện và đánh giá Linear SVM.
- Đánh giá theo Random Split và Temporal Split.
- Thiết lập kết quả Baseline cho các thực nghiệm tiếp theo.

## 8.2. Những phát hiện chính

### Thứ nhất – Tỷ lệ trùng lặp dữ liệu cao

Cả hai bộ dữ liệu đều có tỷ lệ trùng lặp xấp xỉ 50%.

Sau quá trình làm sạch:

- D1 còn 161.211 mẫu.
- D2 còn 47.954 mẫu.

### Thứ hai – Dữ liệu mất cân bằng lớp nghiêm trọng

Tỷ lệ Malware chỉ chiếm:

- D1: 8,31%.
- D2: 7,03%.

Điều này cho thấy cần chú trọng các chỉ số đánh giá phản ánh khả năng phát hiện lớp thiểu số.

### Thứ ba – D2 có không gian đặc trưng lớn

D2 có 16.978 chiều đặc trưng, lớn gấp khoảng 14,65 lần D1.

Đặc điểm này đặt ra yêu cầu cao hơn về bộ nhớ và chi phí tính toán.

### Thứ tư – Hiệu năng đánh giá theo thời gian thấp hơn đánh giá ngẫu nhiên

Tất cả các mô hình đều có giá trị Temporal AUT(F1) thấp hơn Random F1.

Trường hợp đáng chú ý nhất là Linear SVM trên D2:

- Random F1: 0.7240.
- Temporal AUT(F1): 0.1618.

Kết quả này cho thấy cần đánh giá mô hình theo thời gian khi nghiên cứu khả năng triển khai trong môi trường thực tế.

### Thứ năm – MLP đạt kết quả Baseline tốt hơn

MLP đạt kết quả AUT(F1) cao nhất trên cả hai bộ dữ liệu.

| Dataset | Mô hình tốt nhất | AUT(F1) |
|---|---|---:|
| D1 | MLP | **0.7149** |
| D2 | MLP | **0.5988** |

## 8.3. Kết luận chung

Kết quả thực nghiệm tại mốc B0 cho thấy các mô hình phát hiện mã độc có thể đạt hiệu năng cao khi đánh giá bằng phương pháp chia ngẫu nhiên, nhưng gặp nhiều thách thức khi được đánh giá trên dữ liệu xuất hiện trong tương lai.

Sự chênh lệch giữa Random F1 và Temporal AUT(F1), kết hợp với sự biến động của F1-score theo từng tháng, cho thấy nhu cầu nghiên cứu sâu hơn về khả năng thích nghi của mô hình trước sự thay đổi của dữ liệu.

Đây là cơ sở để triển khai các phương pháp cải tiến tại mốc B1, hướng tới mục tiêu nâng cao khả năng duy trì hiệu năng, giảm ảnh hưởng của sự thay đổi phân phối dữ liệu và cải thiện khả năng phát hiện Malware trong môi trường thực tế.

---

# 9. Tài liệu và nguồn dữ liệu thực nghiệm

## 9.1. Mã nguồn

| File | Chức năng |
|---|---|
| `run_experiment_4.py` | Thực hiện quy trình tiền xử lý, huấn luyện và đánh giá Baseline |

## 9.2. File kết quả

| File | Nội dung |
|---|---|
| `summary_3.json` | Kết quả thực nghiệm Dataset D1 |
| `summary (1)_2.json` | Kết quả thực nghiệm Dataset D2 |

## 9.3. Các hàm xử lý chính

| Tên hàm | Chức năng |
|---|---|
| `_to_binary_labels()` | Chuẩn hóa nhãn nhị phân |
| `_extract_matrix()` | Trích xuất và chuẩn hóa ma trận |
| `_deduplicate_samples()` | Loại bỏ bản ghi trùng lặp |
| `load_npz_folder()` | Nạp dữ liệu từ thư mục NPZ |
| `_to_memmap()` | Ánh xạ ma trận vào file trên ổ đĩa |
| `fit_scaler_chunked()` | Tính tham số chuẩn hóa theo khối |
| `apply_scaler_chunked()` | Áp dụng chuẩn hóa theo khối |

## 9.4. Các thư viện liên quan

| Thư viện | Chức năng |
|---|---|
| NumPy | Xử lý ma trận và dữ liệu số |
| SciPy | Xử lý ma trận thưa |
| Scikit-learn | Huấn luyện và đánh giá mô hình |
| Hashlib | Tính giá trị băm BLAKE2b |
| GC | Quản lý và thu hồi bộ nhớ |
| Pathlib | Quản lý đường dẫn file |
| Pandas | Hỗ trợ phân tích dữ liệu và kiểm tra thời gian |

---

> **Ghi chú về phạm vi báo cáo:** Báo cáo được tổng hợp từ mô tả mã nguồn và số liệu log thực nghiệm đã cung cấp. Các đoạn code trong tài liệu mang tính minh họa cho logic xử lý. Những đề xuất kiểm tra, tối ưu và hướng phát triển B1 chưa được xem là kết quả thực nghiệm đã hoàn thành.

---

**Kết thúc báo cáo – Baseline B0 | Review 1**