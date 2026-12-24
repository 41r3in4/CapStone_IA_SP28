# Tích hợp B1 và so sánh với B0

**Capstone IA27SP-08 · Review 1 · Windows PowerShell · Python 3.12**

B1 trả lời câu hỏi thực nghiệm “Khi huấn luyện lại bằng toàn bộ dữ liệu quá khứ đã có nhãn, F1 thay đổi thế nào và nhóm phải dùng thêm bao nhiêu nhãn, bao nhiêu thời gian?”

Dùng lại môi trường Python và các tập chia của Random và B0. Bắt đầu ở **mục 1**, kiểm tra cả hai dataset ở **mục 3**, rồi chọn lượt chạy ở **mục 4**. Nếu đã có kết quả D1, làm mục 1 rồi đến mục 5. Để xem file này trong VS Code, nhấn **Ctrl + Shift + V**.

| Mục | Bạn sẽ làm gì? |
|---|---|
| 1–2 | Kiểm tra môi trường, tìm đúng tập chia và kết quả B0. |
| 3 | Đối chiếu dữ liệu, lịch học và dự đoán B0 mà chưa huấn luyện. |
| 4 | Chạy thử ngắn hoặc chạy đủ hai mô hình và hai chu kỳ. |
| 5–6 | Xác minh CSV, đọc AUT, chênh lệch so với B0 và chi phí cập nhật. |
| 7 | Tìm đoạn mã tích hợp và giải thích cách tránh rò rỉ dữ liệu. |
| 8–9 | Chạy nhiều seed, xử lý lỗi và bàn giao cho báo cáo RQ1. |

## 1. Mở PowerShell và kiểm tra Python

Mở PowerShell tại thư mục gốc của repo hoặc trong `android-drift/`. Chạy các khối lệnh trong cùng cửa sổ. Nếu mở terminal mới, chạy lại khối đầu để đặt thư mục và biến Python.

```powershell
if (Test-Path -LiteralPath './android-drift/src') { Set-Location -LiteralPath './android-drift' }
if (!(Test-Path -LiteralPath './src/baselines/b0_no_update.py')) { throw 'Mo terminal tai thu muc repo hoac android-drift' }
$pythonBaseline = '.\.venv-baselines\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
Get-ChildItem -LiteralPath .\src\baselines -File | Select-Object Name, Length
Test-Path -LiteralPath $pythonBaseline
```

**Nếu đã chạy bằng cấu trúc thư mục cũ**, hãy đặt `$pythonBaseline` trỏ đến `Scripts/python.exe` của môi trường Python 3.12 hiện có. Để dùng lại dữ liệu, truyền `--splits` trỏ đến thư mục của dataset và seed (chứa `temporal/` và `random/`). Với B1, đặt `--b0` trỏ tới kết quả B0 tương ứng. Khi kiểm tra kết quả đã có, truyền `--output` và `--splits` kèm hai đường dẫn riêng. Khi huấn luyện, luôn chọn thư mục đầu ra mới.


Nếu thấy `True`, bỏ qua phần cài mới. B1 sử dụng đúng các phiên bản trong [requirements-baselines.txt](../requirements-baselines.txt). Không tạo lại môi trường Python 3.14 lên thư mục 3.12 đang dùng.

**Chỉ khi chưa có môi trường** — Cần cài Python 3.12 64-bit. Nếu đã dùng `.venv-baselines-312` trong hướng dẫn Random và B0, đổi biến `$pythonBaseline` cho đúng đường dẫn thay vì tạo thêm môi trường.

```powershell
if (Test-Path -LiteralPath '.venv-baselines') { throw 'Thu muc da ton tai. Kiem tra lai duong dan Python.' }
py -3.12 -m venv .venv-baselines
if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc moi truong' }
& $pythonBaseline -m pip install --only-binary=:all: -r requirements-baselines.txt
```

**Kiểm tra sau khi mở terminal** — Ba lệnh sau lần lượt kiểm tra thư viện, tham số chương trình và bốn kiểm thử lịch học trên dữ liệu nhỏ.

```powershell
& $pythonBaseline -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra thu vien' }
& $pythonBaseline src/baselines/b1_retraining.py --help
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra Python va thu muc src' }
& $pythonBaseline -m unittest discover -s tests -p 'test_b1_retraining.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Kiem thu lich hoc that bai' }
```

Bạn cần thấy `No broken requirements found.` và `Ran 4 tests` cùng `OK`. Các dòng huấn luyện trong kiểm thử là dữ liệu giả lập.

## 2. Xác định đúng đầu vào

```text
android-drift/
├── src/
│   ├── baselines/      b0_no_update.py, b1_retraining.py, random_split.py
│   ├── datasets/       Đọc đặc trưng và đối chiếu dữ liệu
│   ├── evaluation/     verify_b1.py, verify_b0.py, metrics.py, aut.py
│   └── models/         svm.py, mlp.py, training.py
├── tests/test_b1_retraining.py
├── data/
│   ├── gen_apigraph_drebin/   D1, 73 NPZ và family_idx.json
│   ├── gen_androzoo_drebin/   D2, 25 NPZ và family_idx.json
│   └── splits/                D1_s42/temporal/ và D2_s42/temporal/
└── results/metrics/
    ├── b0/                    D1_s42_trial/ và D2_s42_trial/
    └── b1/                    Kết quả huấn luyện lại
```

```powershell
foreach ($ds in 'D1','D2') {
    $tag = $ds + '_s42'
    $split = "data/splits/$tag/temporal"
    $b0 = "results/metrics/b0/$tag" + '_trial'
    $paths = @("$split/train.csv", "$split/plans.json", "$split/summary.json",
               "$b0/summary.json", "$b0/predictions_b0_svm.csv", "$b0/predictions_b0_mlp.csv")
    foreach ($path in $paths) {
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Thieu $path" }
    }
    $count = @(Get-ChildItem -LiteralPath "$split/test" -Filter '*.csv' -File).Count
    $ref = Get-Content -LiteralPath "$b0/summary.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    "$tag | $count thang | B0 seed $($ref.seed) | MLP $($ref.mlp_epochs) epoch"
}
```

Hai lượt thử đang dùng seed 42 và MLP 1 epoch. D1 có 72 tháng, D2 có 24 tháng. Nếu thiếu dữ liệu hoặc kết quả B0, làm theo [hướng dẫn Random và B0](RANDOM_AND_B0.md), mục 1–4. Khi đã có hai tập chia khớp thì không chia lại.

**Ý nghĩa tham số**

| Tham số | Cách dùng |
|---|---|
| `--dataset D1` hoặc `--dataset D2` | Chọn nguồn. Cả hai đều dùng Temporal Split của chia dữ liệu. |
| `--splits data/splits/D1_s42` | Trỏ vào thư mục **cha** của `temporal/`. Khi bỏ qua, chương trình tự ghép đường dẫn theo dataset và seed. Không dùng Random để huấn luyện B1. |
| `--b0 results/metrics/b0/D1_s42_trial` | Trỏ vào kết quả Random và B0. Nên truyền để đối chiếu ID, label, tháng, seed, hash tập chia, epoch MLP và AUT. Nếu bỏ qua, bảng chỉ có B1 và các cột so sánh sẽ trống. |
| `--model` | `svm`, `mlp` hoặc `both`. Mặc định `both`. |
| `--method` | `B1_monthly`, `B1_6monthly` hoặc `both`. Mặc định `both`. Phân biệt chữ hoa, chữ thường. |
| `--epochs` | Số epoch của MLP **cho từng lần fit**. Mặc định 25. Dùng `1` để khớp các lượt thử Random và B0 hiện tại. Tham số này không thay đổi SVM. |
| `--output` | Chọn thư mục mới. Mặc định `results/metrics/b1/<dataset>_s<seed>`. Chương trình không ghi đè. |
| `--aut24-start YYYY-MM` | D2 tự dùng 24 tháng. D1 để trống AUT24 nếu chưa chốt cửa sổ. Xem mục 6. |

## 3. Kiểm tra trước khi huấn luyện

Chạy từng lệnh dưới đây. `--check-only` kiểm tra dữ liệu và dự đoán B0, không tạo kết quả huấn luyện.

Các lệnh D1 trong mục 3–4 khớp với lượt thử hiện tại có `aut24_months` rỗng. Nếu bạn dùng B0 đã chọn 24 tháng, thêm `--aut24-start` cùng tháng bắt đầu vào mọi lệnh `b1_retraining.py` cho D1, kể cả lượt SVM ngắn. Ví dụ nhóm chọn 01/2013 thì thêm `--aut24-start 2013-01`.

```powershell
& $pythonBaseline src/baselines/b1_retraining.py --dataset D1 --seed 42 --epochs 1 --b0 results/metrics/b0/D1_s42_trial --check-only
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra lai D1' }
& $pythonBaseline src/baselines/b1_retraining.py --dataset D2 --seed 42 --epochs 1 --b0 results/metrics/b0/D2_s42_trial --check-only
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra lai D2' }
```

Dữ liệu cục bộ chưa lọc vector cho các mốc sau. Số lần fit trong bảng được tính cho **một model, một seed**, gồm cả lần học năm đầu.

| Chỉ tiêu | D1 · APIGraph | D2 · AndroZoo |
|---|---:|---:|
| Train ban đầu | 30.533 mẫu năm 2012 | 45.489 mẫu năm 2019 |
| Chuỗi test | 01/2013–12/2018 | 01/2020–12/2021 |
| Tổng mẫu test mỗi nhánh | 289.782 | 54.565 |
| B1 hằng tháng | 72 fit = 1 ban đầu + 71 cập nhật | 24 fit = 1 ban đầu + 23 cập nhật |
| B1 mỗi 6 tháng | 12 fit = 1 ban đầu + 11 cập nhật | 4 fit = 1 ban đầu + 3 cập nhật |

Cả hai lệnh cần in `B0 svm` và `B0 mlp` khớp ID, nhãn, tháng và AUT. D1 có thể báo chưa chọn cửa sổ 24 tháng. Nếu có thông báo lỗi, xem mục 9 trước khi huấn luyện.

## 4. Chạy B1 trên dữ liệu thật

Chạy tuần tự để giảm tải RAM. Nên bắt đầu với D1 vì D1 có 1.159 đặc trưng, D2 có 16.978. D2 có ít tháng hơn nhưng mỗi lần fit có thể tốn nhiều thời gian và bộ nhớ hơn. Không chuyển sang terminal khác để chạy D2 đồng thời.

### 4.1. Tùy chọn chạy ngắn trước

Chỉ chạy SVM và chu kỳ 6 tháng trên D1. Lệnh này vẫn kiểm thử đủ 72 tháng nhưng chỉ fit 12 lần. Nếu chỉ muốn chạy đủ hai mô hình, có thể bỏ qua mục này.

```powershell
& $pythonBaseline src/baselines/b1_retraining.py --dataset D1 --seed 42 --model svm --method B1_6monthly --b0 results/metrics/b0/D1_s42_trial --output results/metrics/b1/D1_s42_svm_6m
if ($LASTEXITCODE -ne 0) { throw 'Chua hoan tat D1 SVM 6 thang' }
& $pythonBaseline src/evaluation/verify_b1.py --output results/metrics/b1/D1_s42_svm_6m
```

### 4.2. D1 · SVM và MLP, cả hai chu kỳ

```powershell
& $pythonBaseline src/baselines/b1_retraining.py --dataset D1 --seed 42 --model both --method both --epochs 1 --b0 results/metrics/b0/D1_s42_trial --output results/metrics/b1/D1_s42_trial
if ($LASTEXITCODE -ne 0) { throw 'D1 chua chay xong' }
& $pythonBaseline src/evaluation/verify_b1.py --output results/metrics/b1/D1_s42_trial
```

### 4.3. D2 · SVM và MLP, cả hai chu kỳ

```powershell
& $pythonBaseline src/baselines/b1_retraining.py --dataset D2 --seed 42 --model both --method both --epochs 1 --b0 results/metrics/b0/D2_s42_trial --output results/metrics/b1/D2_s42_trial
if ($LASTEXITCODE -ne 0) { throw 'D2 chua chay xong' }
& $pythonBaseline src/evaluation/verify_b1.py --output results/metrics/b1/D2_s42_trial
```

Mỗi dòng `train=...` đánh dấu một lần fit. Với chu kỳ 6 tháng, các tháng giữ nguyên mô hình vẫn có dự đoán và chỉ số trong CSV. Chờ dòng **Hoàn tất** sau đó kiểm tra có bốn dòng `OK` cho mỗi dataset chạy đủ.

## 5. Kiểm tra kết quả và đọc báo cáo

### 5.1. Mở kết quả đã có

Ví dụ sau đọc kết quả D1 của mục 4.2. Đặt `$out` theo đúng thư mục đã chạy.

```powershell
$out = 'results/metrics/b1/D1_s42_trial'
& $pythonBaseline src/evaluation/verify_b1.py --output $out
if ($LASTEXITCODE -ne 0) { throw 'Chua xac minh duoc ket qua' }
Get-ChildItem -LiteralPath $out -File | Select-Object Name,Length
Import-Csv "$out/comparison.csv" |
    Select-Object model,method,fit_count,refit_count,new_labels,labels_unused,update_s |
    Format-Table -AutoSize
Import-Csv "$out/comparison.csv" |
    Select-Object model,method,b0_aut_f1_full,aut_f1_full,delta_aut_f1_full,aut_f1_24 |
    Format-Table -AutoSize
```

Muốn đọc D2 sau mục 4.3, đổi dòng đầu thành `$out = 'results/metrics/b1/D2_s42_trial'`. Đối với bộ chia tùy chỉnh, truyền thêm `--splits` vào lệnh xác minh giống khi huấn luyện.

**Mốc đối chiếu D1 cho seed 42** — Lượt `D1_s42_trial` dùng seed 42, MLP 1 epoch, giữ mọi dòng. Cả bốn nhánh đã qua xác minh với 289.782 dự đoán mỗi nhánh. Đây là AUT(F1) trên 72 tháng, chưa có AUT24. Thời gian dưới đây chỉ tính các lần cập nhật, có thể thay đổi theo máy và tải hệ thống.

| Mô hình | Chu kỳ học lại | AUT B0 | AUT B1 | Chênh B1 − B0 | Tổng giây cập nhật |
|---|---|---:|---:|---:|---:|
| SVM | Hằng tháng | 0,6597 | 0,8899 | +0,2302 | 251,98 |
| SVM | Mỗi 6 tháng | 0,6597 | 0,8745 | +0,2148 | 25,33 |
| MLP | Hằng tháng | 0,7176 | 0,8502 | +0,1326 | 95,33 |
| MLP | Mỗi 6 tháng | 0,7176 | 0,8226 | +0,1050 | 12,01 |

Ví dụ với SVM, cập nhật hằng tháng tăng AUT(F1) thêm khoảng 0,0154 so với cập nhật mỗi 6 tháng, đồng thời tốn thêm khoảng 226,65 giây. Cần thêm các seed và kết quả D2 để đánh giá mức độ ổn định của chênh lệch này.

### 5.2. Tám file đầu ra khi chạy đủ

| Tên file | Dùng để làm gì? |
|---|---|
| `comparison.csv` | Mở đầu tiên để so sánh bốn cặp mô hình và chu kỳ. Có AUT, chênh lệch, số nhãn, số lần học và thời gian. |
| `metrics.csv` | Một dòng cho từng tháng, model và chu kỳ. Dùng để vẽ F1, FNR, FPR theo thời gian. |
| `training_history.csv` | Chỉ ghi khi có fit. Xem `last_train_file` để biết dữ liệu mới nhất được phép dùng. |
| `predictions_b1_monthly_svm.csv` và `predictions_b1_monthly_mlp.csv` | ID, tháng, nhãn thật, điểm, dự đoán từng mẫu của B1 hằng tháng. |
| `predictions_b1_6monthly_svm.csv` và `predictions_b1_6monthly_mlp.csv` | Dự đoán từng mẫu của B1 mỗi 6 tháng. |
| `summary.json` | Cấu hình, hash bộ chia và mã, phiên bản thư viện, cửa sổ AUT24, thông tin B0, kết quả và hash CSV. Được ghi cuối cùng. |

| Số dòng, bỏ qua tiêu đề | D1 | D2 |
|---|---:|---:|
| `comparison.csv` | 4 | 4 |
| `metrics.csv` | 288 | 96 |
| `training_history.csv` | 168 | 56 |
| Mỗi file dự đoán khi giữ mọi dòng | 289.782 | 54.565 |

Các số trên áp dụng khi chạy `--model both --method both`. Khi chỉ chạy một model hoặc một chu kỳ, script xác minh tự dùng cấu hình trong `summary.json`.

### 5.3. Xem mô hình có học đúng lịch không

Sau khi đặt `$out` ở mục 5.1, xem bảy tháng test đầu của SVM theo chu kỳ 6 tháng.

```powershell
Import-Csv "$out/metrics.csv" |
    Where-Object { $_.model -eq 'svm' -and $_.method -eq 'B1_6monthly' } |
    Select-Object -First 7 window,train_samples,new_labels,labels_received,update_s,f1 |
    Format-Table -AutoSize
```

Sáu dòng đầu phải có cùng `train_samples`, `new_labels = 0` và `update_s = 0`. Ở dòng thứ bảy, `new_labels` bằng tổng số mẫu của sáu tháng trước. Ví dụ, tại 07/2020 trên D2, B1 được huấn luyện bằng năm 2019 và 01–06/2020, rồi mới chấm 07/2020.

## 6. Giải thích các cột quan trọng khi bảo vệ

| Cột | Ý nghĩa |
|---|---|
| `fit_count` và `refit_count` | Tổng số lần huấn luyện và số lần học lại sau lần đầu. Chênh nhau đúng một. |
| `initial_train_s` | Số giây học từ năm đầu. Ghi riêng với chi phí cập nhật. |
| `update_s` | Thời gian gọi hàm huấn luyện lại, gồm chọn dòng trong ma trận. Bảng tổng hợp cộng mọi lần cập nhật. Không bao gồm nạp NPZ hoặc ghi CSV. |
| `predict_s` | Thời gian lấy dữ liệu test và dự đoán, tính bằng giây. |
| `labels_received` | Giả định có nhãn thật của toàn bộ mẫu sau khi dự đoán mỗi tháng. Đây là số nhãn trong mô phỏng, không phải số lượt người thật gán nhãn. |
| `new_labels` | Số nhãn sau năm đầu được dùng để học lần đầu tại kỳ cập nhật. Mẫu cũ xuất hiện lại trong train không bị tính thêm. |
| `labels_unused` | Nhãn đã nhận nhưng chưa dùng để cập nhật trước khi kết thúc chuỗi test. |
| `aut_f1_full` và `aut_fnr_full` | AUT của F1 và FNR trên toàn chuỗi. AUT(F1) cao hơn là tốt hơn. AUT(FNR) thấp hơn là tốt hơn. |
| `delta_aut_f1_full` | AUT(F1) của B1 trừ AUT(F1) của B0 trên cùng chuỗi. Số dương là cải thiện. Ví dụ, 0,03 tương ứng tăng 3 điểm phần trăm. |
| `aut_f1_24`, `b0_aut_f1_24`, `delta_aut_f1_24` | Cùng cách tính trên 24 tháng đã chọn. Không so AUT 72 tháng với AUT 24 tháng. |

**Vì sao số nhãn đã dùng khác nhau?** Trên D2, lần học hằng tháng cuối diễn ra trước test 12/2021, dùng dữ liệu đến hết 11/2021. Lần học 6 tháng cuối diễn ra trước test 07/2021, dùng đến hết 06/2021. Cả hai cùng nhận nhãn của mọi tháng. Chênh lệch nhãn đã dùng đến từ lịch cập nhật, chưa chứng minh tiết kiệm chi phí gán nhãn.

**Cửa sổ D1** — Chốt tháng bắt đầu trước khi xem điểm để chọn cửa sổ. Nếu nhóm chọn 01/2013–12/2014 thì thêm `--aut24-start 2013-01` vào cả lệnh kiểm tra và lệnh chạy D1, chọn thư mục mới. Nếu B0 đã ghi cửa sổ, phải dùng cùng cửa sổ. Nếu B0 chưa có cửa sổ, chương trình có thể tính lại AUT24 từ dự đoán B0 trên cửa sổ đã chọn. Ô trống có thể do chưa chọn giai đoạn, thiếu B0 hoặc chỉ số không xác định. Không thay ô trống bằng 0.

**Cách báo cáo** — Ghép cùng dataset, seed, mô hình và cửa sổ thời gian. Với mỗi chu kỳ, ghi AUT(F1) B0, AUT(F1) B1, chênh lệch, tổng giây cập nhật và số nhãn mới đã dùng. RQ1 so Random với B0 tại Random và B0. Phần B1 ở đây bổ sung bằng chứng về lợi ích và chi phí của việc học lại.

## 7. Phần tích hợp B1 nằm ở đâu?

1. [temporal_split.py](../src/preprocessing/temporal_split.py) tạo `plans.json` với hai trường `train_files` và `refit_before_test`.
2. Trong [b1_retraining.py](../src/baselines/b1_retraining.py), `check_schedule()` tính lại lịch dự kiến. `load_temporal()` kiểm tra hash, mốc thời gian, ID gốc, nhãn, trùng dòng và độ phủ dữ liệu. Không chấp nhận file train chứa tháng hiện tại, dữ liệu tương lai hoặc thêm tháng giữa chu kỳ 6 tháng.
3. `compare_reference()` đối chiếu dự đoán B0 nếu có `--b0`. `main()` gọi `evaluate()` riêng cho từng cặp mô hình và chu kỳ.
4. Trong `evaluate()`, tìm `if rule["refit_before_test"]`. Khi đến kỳ, chương trình ghép đúng các chỉ số từ `train_files` và gọi `fit_once()` để tạo mô hình mới từ đầu. Giữa hai kỳ cập nhật, mô hình được giữ nguyên.
5. Chương trình gọi `predict()` cho tháng hiện tại rồi mới dùng nhãn để chấm điểm. Các nhãn này chỉ có thể vào train ở kỳ sau. Mọi dự đoán dùng cùng ID và thứ tự với Temporal Split của B0.
6. [verify_b1.py](../src/evaluation/verify_b1.py) đọc lại CSV, đối chiếu hash, ID, nhãn, điểm, ma trận nhầm lẫn, thời gian, số lần fit và tính lại AUT. Chương trình không gọi huấn luyện.

B1 dùng lại [hàm huấn luyện chung với B0](../src/models/training.py). D1 sử dụng LinearSVC, D2 dùng SGDClassifier với hinge loss. MLP có 32 nút ẩn, ReLU, tốc độ học 0,05, batch 64 và ngưỡng 0,5. Mỗi lần học lại khởi tạo từ đầu với cùng seed. Không dùng trọng số của B0 hay Random.

## 8. Chạy nhiều seed sau khi đã có B0 tương ứng

**Chỉ dùng phần này khi nhóm đã thống nhất cấu hình.** Mẫu dưới đọc đúng đầu ra của mục 7 trong [hướng dẫn Random và B0](RANDOM_AND_B0.md). Trước khi chạy, đặt lại tên đợt, seed và số epoch cho khớp với các lượt B0 đã hoàn thành. Các giá trị 42–46 và 25 epoch là ví dụ. Thư mục `review1_v1` cần chứa cả `splits/temporal` và `results` trong từng thư mục con như `D1_s42`. Đường dẫn này khác lượt thử một seed.

Để tránh vô tình chạy hàng giờ, vòng lặp dưới mặc định chỉ kiểm tra. Chạy một lần với `$runTraining = $false`. Sau khi tất cả đều qua, đổi thành `$true` rồi chạy lại khối. Với D1, chương trình lấy tháng bắt đầu từ báo cáo B0 của đúng seed.

```powershell
$runTraining = $false
$source = 'results/metrics/b0/review1_v1'
$dest = 'results/metrics/b1/review1_v1'
$seeds = @(42,43,44,45,46)
$epochs = 25
foreach ($ds in 'D1','D2') {
    foreach ($seed in $seeds) {
        $tag = $ds + "_s$seed"
        $splits = "$source/$tag/splits"
        $b0 = "$source/$tag/results"
        $out = "$dest/$tag"
        $s = Get-Content -LiteralPath "$b0/summary.json" -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
        if ($s.mlp_epochs -ne $epochs) { throw "Khac so epoch o $tag" }
        $options = @('--dataset',$ds,'--seed',$seed,'--epochs',$epochs,'--splits',$splits,'--b0',$b0)
        if ($ds -eq 'D1') {
            if ($s.aut24_months.Count -ne 24) { throw "Chua co cua so AUT24 cua B0 o $tag" }
            $options += @('--aut24-start', $s.aut24_months[0])
        }
        if (!$runTraining) {
            & $pythonBaseline src/baselines/b1_retraining.py @options --check-only
            if ($LASTEXITCODE -ne 0) { throw "Kiem tra that bai o $tag" }
            continue
        }
        if (Test-Path -LiteralPath $out) { throw "Chon thu muc moi hoac bo qua luot da xong: $tag" }
        & $pythonBaseline src/baselines/b1_retraining.py @options --output $out
        if ($LASTEXITCODE -ne 0) { throw "Loi huan luyen o $tag" }
        & $pythonBaseline src/evaluation/verify_b1.py --output $out --splits $splits
        if ($LASTEXITCODE -ne 0) { throw "Loi xac minh o $tag" }
    }
}
```

Với hai model và hai chu kỳ, một seed gồm 168 lần fit trên D1 và 56 lần trên D2. Năm seed có 1.120 lần fit. Chỉ sau khi chạy và xác minh tất cả, gộp các bảng theo đúng danh sách seed.

```powershell
$combined = foreach ($ds in 'D1','D2') {
    foreach ($seed in $seeds) {
        $tag = $ds + "_s$seed"
        $table = @(Import-Csv -LiteralPath "$dest/$tag/comparison.csv" -ErrorAction Stop)
        if ($table.Count -ne 4) { throw "Thieu ket qua $tag" }
        $table
    }
}
$combined | Export-Csv -LiteralPath "$dest/tong_hop_B1.csv" -Encoding UTF8 -NoTypeInformation -NoClobber
$combined.Count
```

Kết quả mong đợi là **40 dòng** khi có đủ năm seed. Mỗi dòng là một cặp model và chu kỳ cho đúng dataset và seed. Giữ số liệu gốc để tính thống kê. Thời gian phụ thuộc cấu hình máy và tải hệ thống.

## 9. Xử lý sự cố và bàn giao

| Hiện tượng | Cách xử lý |
|---|---|
| Thiếu `src` hoặc `driftlab` | Kiểm tra cấu trúc thư mục và chạy lại mục 1. |
| Không tìm thấy `temporal/summary.json` | Kiểm tra seed hoặc truyền `--splits` đến thư mục cha. Không trỏ thẳng tới `plans.json` hay `temporal`. |
| Sai hash tập chia, ID, số tháng, AUT hoặc nhãn B0 | Đối chiếu đúng bộ chia đã sinh ra kết quả B0. Nếu nguồn đã thay đổi, tạo lại cả B0 và B1 trong các thư mục mới. Không sửa tay CSV. |
| B0 dùng 1 epoch nhưng B1 dùng 25 | Với lượt thử, truyền `--epochs 1` cho cả kiểm tra và huấn luyện. Muốn dùng 25, cần B0 chạy cùng cấu hình. |
| `Chọn --output mới` hoặc phiên trước bị ngắt | Xem có `summary.json` và chạy xác minh. Nếu chạy lại, dùng đường dẫn mới như `results/metrics/b1/D1_s42_trial_v2`. Chương trình chưa hỗ trợ tiếp tục giữa một chu kỳ đang dở. |
| Máy thiếu RAM hoặc chạy lâu | Thử một mô hình và một chu kỳ, ưu tiên D1. Không chạy song song hai dataset. Giảm epoch chỉ tác động đến MLP. |
| Lệnh chạy không in tiếng Việt | Đặt `$env:PYTHONUTF8 = '1'` hoặc thêm `-X utf8` sau `& $pythonBaseline`. |
| Delta hoặc AUT24 để trống | Kiểm tra tham số `--b0`, cửa sổ tháng của D1 và F1 bị thiếu. Không tự điền số 0. |

**Danh sách bàn giao**

- [ ] Lưu cấu hình, seed, số epoch, chính sách lọc vector và cửa sổ 24 tháng của D1 nếu có.
- [ ] Giữ đúng `temporal/`, kết quả B0 và thư mục B1 tương ứng. Xác minh lại bằng `verify_b1.py`.
- [ ] Dùng `comparison.csv` làm bảng chi phí và hiệu năng. Dùng `metrics.csv` để vẽ F1 theo thời gian. Dùng `training_history.csv` để giải thích từng mốc học lại.
- [ ] Ghi rõ đây là chạy thử hay kết quả chính thức. Không kết luận từ một seed hoặc từ dữ liệu mô phỏng.
- [ ] Sao lưu riêng kết quả cho nhóm vì `results/metrics/b0/` và `results/metrics/b1/` được Git bỏ qua. Không cần sao chép môi trường ảo.
