# Chạy Random Baseline và B0 từ đầu đến cuối

**Capstone IA27SP-08 · Review 1 · Windows PowerShell · Python 3.12**

Bạn sẽ tạo hai bộ chia cho mỗi dataset, huấn luyện SVM và MLP riêng cho từng nhánh, kiểm tra dự đoán và tổng hợp số liệu cho RQ1. Toàn bộ quy trình dùng đặc trưng NPZ có sẵn. Không cần chạy APK.

| Bạn đang ở đâu? | Bắt đầu từ đâu? |
|---|---|
| Máy bạn đã có `.venv-baselines` | Chạy mục 1, bỏ qua 2A, chạy 2B rồi làm mục 3–6. |
| Máy mới có mã nguồn và dữ liệu | Làm từ mục 1, gồm cả 2A. |
| Đã chia dữ liệu đúng cấu hình | Chạy mục 1 và 2B. Chuyển đến bước **Kiểm tra** của D2 hoặc D1. |
| Đã có kết quả chạy thử | Đọc mục 5–6. Chỉ dùng mục 7 khi nhóm đã chốt cấu hình. |
| Gặp lỗi hoặc muốn chạy lại | Xem mục 8. Mục 9 là danh sách bàn giao. |

**Cách dùng** — Mở file bằng VS Code và nhấn **Ctrl + Shift + V** để xem trước. Chạy từng khối `powershell` trong cùng một terminal. Khối `text` chỉ minh họa kết quả. Nếu thấy `Traceback`, `Error` hoặc `throw`, dừng tại bước đó trước khi chạy tiếp.

## 1. Mở đúng thư mục và kiểm tra đầu vào

Mở PowerShell tại thư mục gốc của repo hoặc trong `android-drift/`. Chạy các khối lệnh trong cùng cửa sổ. Nếu mở terminal mới, chạy lại khối đầu để đặt thư mục và biến Python.

```powershell
if (Test-Path -LiteralPath './android-drift/src') { Set-Location -LiteralPath './android-drift' }
if (!(Test-Path -LiteralPath './src/baselines/b0_no_update.py')) { throw 'Mo terminal tai thu muc repo hoac android-drift' }
$pythonBaseline = '.\.venv-baselines\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
Get-Location
Test-Path -LiteralPath $pythonBaseline
```

**Nếu đã chạy bằng cấu trúc thư mục cũ**, hãy đặt `$pythonBaseline` trỏ đến `Scripts/python.exe` của môi trường Python 3.12 hiện có. Để dùng lại dữ liệu, truyền `--splits` trỏ đến thư mục của dataset và seed (chứa `temporal/` và `random/`). Với B1, đặt `--b0` trỏ tới kết quả B0 tương ứng. Khi kiểm tra kết quả đã có, truyền `--output` và `--splits` kèm hai đường dẫn riêng. Khi huấn luyện, luôn chọn thư mục đầu ra mới.


`True` nghĩa là đã có file Python của môi trường. Chuyển thẳng đến 2B sau khi kiểm tra đầu vào. `False` nghĩa là cần làm 2A. Mỗi lần mở terminal mới, chạy lại khối trên để khôi phục biến.

```powershell
$files = @(
    'src/baselines/b0_no_update.py', 'src/models/svm.py', 'src/models/mlp.py',
    'requirements-baselines.txt', 'driftlab/drebin.py', 'driftlab/metrics.py',
    'src/baselines/random_split.py', 'src/preprocessing/temporal_split.py'
)
foreach ($path in $files) {
    $file = Get-Item -LiteralPath $path -ErrorAction Stop
    if ($file.Length -eq 0) { throw "File rong: $path" }
    "$path  $($file.Length) bytes"
}
foreach ($dir in 'data/gen_androzoo_drebin', 'data/gen_apigraph_drebin') {
    $count = @(Get-ChildItem -LiteralPath $dir -File -Filter '*_selected.npz' -ErrorAction Stop).Count
    "$dir  $count NPZ"
    if (!(Test-Path -LiteralPath "$dir/family_idx.json")) { throw "Thieu family_idx.json trong $dir" }
}
```

Kiểm tra đủ tám file có nội dung, D2 có **25 NPZ**, D1 có **73 NPZ** và mỗi thư mục dữ liệu có `family_idx.json`. Mỗi dataset gồm một file gộp năm đầu và các file test từng tháng. Đếm file chưa xác nhận được nội dung NPZ. Bước `--check-only` bên dưới sẽ đối chiếu thêm nguồn và tập chia.

## 2. Chuẩn bị Python

### 2A. Chỉ tạo môi trường khi chưa có

Cần Python 3.12 64-bit và kết nối để tải thư viện nếu máy chưa lưu sẵn các gói. Kiểm tra bằng `py -3.12 --version`. Nếu máy thiếu Python 3.12, cài phiên bản này trước hoặc dùng đường dẫn đầy đủ đến `python.exe` của bản 3.12 thay cho `py -3.12`.

```powershell
if (Test-Path -LiteralPath '.venv-baselines') { throw 'Da co thu muc moi truong. Xem muc 2B hoac 8.' }
py -3.12 -m venv .venv-baselines
if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc moi truong Python 3.12' }
& $pythonBaseline -m pip install --only-binary=:all: -r requirements-baselines.txt
if ($LASTEXITCODE -ne 0) { throw 'Cai thu vien chua thanh cong' }
```

### 2B. Kiểm tra môi trường trước khi chạy

```powershell
& $pythonBaseline -c "import sys, numpy, scipy, sklearn, joblib, threadpoolctl; print(sys.executable); print(sys.version.split()[0], numpy.__version__, scipy.__version__, sklearn.__version__, joblib.__version__, threadpoolctl.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra import that bai. Xem muc 8.' }
& $pythonBaseline -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra lai thu vien' }
& $pythonBaseline -X utf8 src/baselines/b0_no_update.py --help
```

Máy đã kiểm tra in ra phiên bản của Python, NumPy, SciPy, scikit-learn, joblib và threadpoolctl theo thứ tự dưới đây.

```text
3.12.10 2.3.5 1.16.3 1.7.2 1.5.2 3.6.0
No broken requirements found.
```

Phần trợ giúp phải hiện `--dataset {D1,D2}`, `--model {svm,mlp,both}` và `--check-only`. Gọi trực tiếp `& $pythonBaseline` là đủ. Không cần kích hoạt `.venv` ở gốc dự án hoặc nâng cấp pip chỉ vì thấy thông báo `[notice]`.

## 3. Chạy thử D2 · AndroZoo

**Mục tiêu lần đầu** — Seed 42, Random phân tầng 80/20, giữ mọi dòng, MLP 1 epoch. Mỗi nhánh huấn luyện mô hình mới. Random chấm một lần trên tập test ngẫu nhiên. B0 chỉ học năm 2019 rồi dự đoán lần lượt từng tháng của 2020–2021 mà không cập nhật.

Chạy tuần tự để hạn chế RAM. Nếu máy đang thiếu RAM, có thể làm D1 ở mục 4 trước. Một epoch vẫn đọc đủ dữ liệu và chỉ giảm số vòng học của MLP.

### 3.1. Chia D2 ngẫu nhiên và theo thời gian

```powershell
& $pythonBaseline src/baselines/random_split.py --input data/gen_androzoo_drebin --output data/splits/D2_s42/random --test-size 0.2 --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Dung o Random D2' }
& $pythonBaseline src/preprocessing/temporal_split.py --input data/gen_androzoo_drebin --output data/splits/D2_s42/temporal --train-start 2019-01 --train-end 2019-12 --test-end 2021-12
if ($LASTEXITCODE -ne 0) { throw 'Dung o Temporal D2' }
```

### 3.2. Kiểm tra trước khi huấn luyện

```powershell
& $pythonBaseline src/baselines/b0_no_update.py --dataset D2 --seed 42 --check-only
if ($LASTEXITCODE -ne 0) { throw 'D2 chua qua kiem tra' }
```

Dữ liệu cục bộ chưa lọc vector cho kết quả sau.

```text
Random train/test = 80043/20011. B0 train = 45489.
B0 test = 24 tháng, từ 2020-01 đến 2021-12.
```

Nếu chỉ có 13 tháng, kiểm tra lại mốc cắt. File `2019-01to2019-12_selected.npz` bao phủ cả năm 2019. Không đưa thêm 11 tháng của năm 2020 vào train.

### 3.3. Huấn luyện và lưu kết quả D2

```powershell
& $pythonBaseline src/baselines/b0_no_update.py --dataset D2 --seed 42 --model both --epochs 1 --output results/metrics/b0/D2_s42_trial
if ($LASTEXITCODE -ne 0) { throw 'D2 chua chay xong' }
Get-ChildItem -LiteralPath results/metrics/b0/D2_s42_trial -File | Select-Object Name, Length
```

Phải thấy bốn lượt chạy, lần lượt `random / svm`, `b0 / svm`, `random / mlp`, `b0 / mlp`, sau đó là dòng **Hoàn tất**. Kiểm tra đủ sáu file, gồm cả `summary.json`, như mục 5 trước khi tiếp tục.

## 4. Chạy thử D1 · APIGraph

### 4.1. Tạo hai bộ chia

```powershell
& $pythonBaseline src/baselines/random_split.py --input data/gen_apigraph_drebin --output data/splits/D1_s42/random --test-size 0.2 --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Dung o Random D1' }
& $pythonBaseline src/preprocessing/temporal_split.py --input data/gen_apigraph_drebin --output data/splits/D1_s42/temporal --train-start 2012-01 --train-end 2012-12 --test-end 2018-12
if ($LASTEXITCODE -ne 0) { throw 'Dung o Temporal D1' }
```

### 4.2. Kiểm tra trước khi huấn luyện

```powershell
& $pythonBaseline src/baselines/b0_no_update.py --dataset D1 --seed 42 --check-only
if ($LASTEXITCODE -ne 0) { throw 'D1 chua qua kiem tra' }
```

```text
Random train/test = 256252/64063. B0 train = 30533.
B0 test = 72 tháng, từ 2013-01 đến 2018-12.
D1 chưa chọn cửa sổ 24 tháng. AUT toàn chuỗi vẫn được tính.
```

Thông báo cuối là bình thường. D1 có 72 tháng. Chỉ tính AUT24 sau khi nhóm chọn trước một giai đoạn 24 tháng liên tiếp. Ví dụ, nếu đã chốt 01/2013–12/2014, thêm `--aut24-start 2013-01` vào cả lệnh kiểm tra và lệnh huấn luyện D1. Không chọn thời điểm theo điểm số sau khi chạy.

### 4.3. Huấn luyện và lưu kết quả D1

```powershell
& $pythonBaseline src/baselines/b0_no_update.py --dataset D1 --seed 42 --model both --epochs 1 --output results/metrics/b0/D1_s42_trial
if ($LASTEXITCODE -ne 0) { throw 'D1 chua chay xong' }
Get-ChildItem -LiteralPath results/metrics/b0/D1_s42_trial -File | Select-Object Name, Length
```

**Nếu mở lại terminal** — Sau mục 1 và 2B, có thể chạy thẳng 3.2 hoặc 4.2 khi đã có hai tập chia. Chương trình tự tìm `data/splits/D2_s42` và `data/splits/D1_s42` theo dataset và seed. Để dùng nơi khác, truyền `--splits` trỏ đến thư mục cha chứa cả `random` và `temporal`.

## 5. Kiểm tra kết quả và tạo bảng tổng hợp

Mỗi thư mục `results/metrics/b0/D2_s42_trial` hoặc `results/metrics/b0/D1_s42_trial` sau khi chạy đủ hai mô hình có sáu file.

| File | Nội dung |
|---|---|
| `metrics.csv` | Mỗi dòng là một mô hình, một nhánh và một cửa sổ test. Có số mẫu, TP, FP, TN, FN, F1, precision, recall, FNR, FPR và thời gian dự đoán. |
| `predictions_random_svm.csv`, `predictions_random_mlp.csv` | ID, kỳ quan sát, nhãn thật, điểm, nhãn dự đoán của test Random. |
| `predictions_b0_svm.csv`, `predictions_b0_mlp.csv` | Các cột tương tự cho test B0, ghép theo tháng. Trong cùng nhánh, SVM và MLP phải chấm cùng ID. |
| `summary.json` | Dataset, seed, hash, tham số, phiên bản thư viện, backend, thời gian học, F1 Random, AUT và chênh lệch. File được ghi cuối lượt chạy. |

### 5.1. Đối chiếu số dòng

| Dataset | Mỗi model có bao nhiêu dòng Random + B0? | Tổng dòng `metrics.csv` | Dự đoán Random / model | Dự đoán B0 / model |
|---|---:|---:|---:|---:|
| D2 | 1 + 24 | 50 | 20.011 | 54.565 |
| D1 | 1 + 72 | 146 | 64.063 | 289.782 |

Các số trên bỏ qua tiêu đề CSV. Số dự đoán áp dụng cho dữ liệu hiện tại khi giữ mọi dòng và chia Random 80/20.

Lệnh dưới đây hiển thị F1 từng tháng của SVM trên D2.

```powershell
Import-Csv results/metrics/b0/D2_s42_trial/metrics.csv |
    Where-Object { $_.method -eq 'b0' -and $_.model -eq 'svm' } |
    Select-Object window, samples, tp, fp, tn, fn, f1, fnr, fpr |
    Format-Table -AutoSize
```

### 5.2. Kiểm tra tự động cả hai dataset

Chạy sau khi hoàn thành mục 3 và 4. [Trình xác minh](../src/evaluation/verify_b0.py) kiểm tra thứ tự ID, tháng, nhãn, số mẫu và chi phí cập nhật B0 cho cả hai mô hình. Nếu đổi thư mục, sửa `--splits` và `--output` tương ứng. Khi thành công, bạn sẽ thấy bốn dòng `OK` và bảng bốn dòng điểm.

```powershell
$trialResults = foreach ($ds in 'D2','D1') {
    $tag = $ds + '_s42'
    $out = "results/metrics/b0/$tag" + '_trial'
    & $pythonBaseline src/evaluation/verify_b0.py --splits "data/splits/$tag" --output $out | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Kiem tra that bai: $out" }
    $s = Get-Content -LiteralPath "$out/summary.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($name in 'svm','mlp') {
        $m = $s.models.$name
        [pscustomobject]@{
            Dataset = $s.dataset
            Seed = $s.seed
            Model = $name
            Backend = $m.b0.backend
            F1Random = $m.random_f1
            AUTFull = $m.b0_aut_f1_full
            AUT24 = $m.b0_aut_f1_24
            Gap24 = $m.random_minus_b0_24
        }
    }
}
$trialResults | Format-Table -AutoSize
```

Nếu cần lưu bảng cho nhóm, chạy lệnh sau. `-NoClobber` bảo vệ file đã tồn tại. Đổi tên file khi xuất lần khác.

```powershell
$trialResults | Export-Csv -LiteralPath results/metrics/b0/tong_hop_trial.csv -NoTypeInformation -Encoding UTF8 -NoClobber
```

## 6. Dùng kết quả để trả lời RQ1

So sánh **cùng dataset, cùng model, cùng seed**. Malware là lớp dương. SVM của D1 dùng `LinearSVC`, SVM của D2 dùng `SGDClassifier` với hinge loss. Điểm SVM là giá trị quyết định có dấu. MLP trả xác suất với ngưỡng 0,5.

| Cột ở mục 5 | Cách diễn giải |
|---|---|
| `F1Random` | F1 trên toàn bộ tập test ngẫu nhiên. Công thức `2TP / (2TP + FP + FN)`. |
| `AUTFull` | Trung bình của `(F1 tháng t + F1 tháng t+1) / 2` trên các cặp tháng liên tiếp. D1 có 71 cặp và D2 có 23 cặp. |
| `AUT24` | AUT(F1) trên đúng 24 tháng. D2 dùng cả chuỗi. D1 để trống nếu chưa chọn cửa sổ. |
| `Gap24` | `F1Random − AUT24`. Giá trị dương nghĩa là F1 Random cao hơn AUT24 của B0. Chênh 0,15 tương ứng 15 điểm phần trăm. |

Nếu mẫu số bằng 0, chỉ số có thể để trống. Không tự đổi thành 0. Không dùng AUT 72 tháng của D1 thay cho AUT24.

**Mốc tham khảo của lần chạy thử trước** · Seed 42, 1 epoch MLP, giữ mọi dòng. Dùng số trong file mới của bạn khi báo cáo. Các số lịch sử sau chỉ để đối chiếu.

| Dataset | Model | F1 Random | AUT toàn chuỗi | Gap24 |
|---|---|---:|---:|---:|
| D2 | SVM | 0,9521 | 0,4978 | 0,4544 |
| D2 | MLP | 0,9008 | 0,4552 | 0,4456 |
| D1 | SVM | 0,9115 | 0,6597 | — |
| D1 | MLP | 0,8884 | 0,7176 | — |

Gap24 được tính trước khi làm tròn. H1 dự kiến F1 Random ≥ 0,95 và Gap24 ≥ 0,15. Một seed chỉ giúp kiểm tra quy trình. Khi diễn giải, xét thêm kích thước train, tỷ lệ lớp và vector lặp. Chưa thể quy toàn bộ chênh lệch cho trôi dạt khái niệm.

## 7. Chạy nhiều seed sau khi thống nhất với nhóm

**Phần tùy chọn.** Để tự thực hành, bạn có thể dừng ở mục 6 rồi làm mục 9. Trước lượt chính thức, thống nhất danh sách seed, tỷ lệ Random, xử lý vector trùng và nhãn xung đột, số epoch, cấu hình mô hình và tháng bắt đầu AUT24 của D1. Mã hiện tại dùng cùng một seed cho Random Split và mô hình.

Ví dụ dưới dùng 42–46, 25 epoch, giữ mọi dòng và Random 80/20. Đây là cấu hình minh họa. Điền tháng đã chốt vào `$startD1`, ví dụ `'2013-01'` nếu nhóm chọn 24 tháng đầu. Mã chặn chạy khi còn để trống. Nếu nhóm muốn giữ lần xuất hiện đầu tiên của mỗi vector, đặt `$filterArgs = @('--deduplicate-vectors')`. Tham số sẽ áp dụng đồng thời cho cả hai bộ chia. Khi đó số mẫu thay đổi.

**Trước khi chạy** — Khai báo `$pythonBaseline` theo mục 1 trong cùng terminal. Đặt tên mới cho `$batch` mỗi khi đổi cấu hình. Mỗi lượt chạy ghi hai thư mục con `splits` và `results` trong `results/metrics/b0/<batch>/<dataset>_s<seed>`. Các kết quả chạy thử ở mục 3–4 vẫn được giữ.

```powershell
$seeds = @(42,43,44,45,46)
$epochs = 25
$testSize = '0.2'
$filterArgs = @()
$startD1 = ''
$batch = 'review1_v1'
$base = "results/metrics/b0/$batch"
if (!$startD1) { throw 'Dien thang bat dau AUT24 cua D1 truoc khi chay' }
if (Test-Path -LiteralPath $base) { throw 'Chon ten batch moi' }
$sets = @(
    @{ds='D2'; src='data/gen_androzoo_drebin'; year=2019; last='2021-12'},
    @{ds='D1'; src='data/gen_apigraph_drebin'; year=2012; last='2018-12'}
)
foreach ($d in $sets) {
    $ds = $d.ds
    $src = $d.src
    $year = $d.year
    $last = $d.last
    $windowArgs = @()
    if ($ds -eq 'D1') { $windowArgs = @('--aut24-start', $startD1) }
    foreach ($seed in $seeds) {
        $folder = "$base/$ds" + "_s$seed"
        $split = "$folder/splits"
        $out = "$folder/results"
        Write-Host "Dang chay $ds seed $seed"
        & $pythonBaseline src/baselines/random_split.py --input $src --output "$split/random" --test-size $testSize --seed $seed @filterArgs
        if ($LASTEXITCODE -ne 0) { throw "Random: $folder" }
        & $pythonBaseline src/preprocessing/temporal_split.py --input $src --output "$split/temporal" --train-start "$year-01" --train-end "$year-12" --test-end $last @filterArgs
        if ($LASTEXITCODE -ne 0) { throw "Temporal: $folder" }
        & $pythonBaseline src/baselines/b0_no_update.py --dataset $ds --seed $seed --splits $split --check-only @windowArgs
        if ($LASTEXITCODE -ne 0) { throw "Check: $folder" }
        & $pythonBaseline src/baselines/b0_no_update.py --dataset $ds --seed $seed --splits $split --model both --epochs $epochs --output $out @windowArgs
        if ($LASTEXITCODE -ne 0) { throw "Train: $folder" }
        & $pythonBaseline src/evaluation/verify_b0.py --splits $split --output $out
        if ($LASTEXITCODE -ne 0) { throw "Verify: $folder" }
    }
}
```

Sau khi mọi lượt đều thành công, xuất bảng tổng hợp. Nếu đã mở terminal mới, khôi phục `$base` và `$seeds` theo đúng lần chạy trước. Đừng chạy lại toàn bộ vòng lặp chỉ để xuất bảng.

```powershell
$report = foreach ($ds in 'D2','D1') {
    foreach ($seed in $seeds) {
        $path = "$base/$ds" + "_s$seed/results/summary.json"
        $s = Get-Content -LiteralPath $path -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
        if ($s.dataset -ne $ds -or $s.seed -ne $seed) { throw "Sai dataset hoac seed: $path" }
        foreach ($name in 'svm','mlp') {
            $m = $s.models.$name
            if (!$m) { throw "Thieu model $name trong $path" }
            [pscustomobject]@{
                Dataset = $ds
                Seed = $seed
                Model = $name
                Backend = $m.b0.backend
                F1Random = $m.random_f1
                AUTFull = $m.b0_aut_f1_full
                AUT24 = $m.b0_aut_f1_24
                Gap24 = $m.random_minus_b0_24
                RandomTrainSec = $m.random.train_s
                B0TrainSec = $m.b0.train_s
            }
        }
    }
}
$report | Export-Csv -LiteralPath "$base/tong_hop.csv" -NoTypeInformation -Encoding UTF8 -NoClobber
$report | Format-Table -AutoSize
```

Với 5 seed khác nhau, bạn có **10 thư mục kết quả, 40 lượt huấn luyện và 20 dòng tổng hợp**. Mỗi dòng ghép Random và B0 của cùng model. Khi tổng hợp cho Review 1, nhóm theo dataset và model, giữ từng seed và báo cáo độ phân tán giữa các seed. Thống nhất đơn vị ghép cặp trước khi kiểm định H1.

## 8. Xử lý lỗi và chạy lại an toàn

| Hiện tượng | Cách xử lý |
|---|---|
| PowerShell không nhận `$pythonBaseline` hoặc `driftlab` | Quay về `android-drift`, chạy lại mục 1 và 2B. |
| `No module named 'numpy'` | Kiểm tra `requirements-baselines.txt` có đủ 5 dòng. Dùng `& $pythonBaseline -m pip install -r requirements-baselines.txt` rồi làm lại 2B. |
| `numpy._core._multiarray_umath` dù pip báo đã cài | Có thể đã tạo Python 3.12 đè lên môi trường 3.14. Dùng cách tạo môi trường riêng ngay bên dưới. Nâng cấp pip không thay các gói biên dịch sai phiên bản. |
| `UnicodeEncodeError` khi in tiếng Việt | Chạy `$env:PYTHONUTF8 = '1'` hoặc thêm `-X utf8` ngay sau `& $pythonBaseline`, trước tên script. |
| `Invalid Drebin archive` hoặc thiếu NPZ | Kiểm tra đúng bộ dữ liệu và file `family_idx.json`. Nếu clone qua Git LFS, kiểm tra đã tải file NPZ thật. |
| `FileExistsError` hoặc `WinError 183` | Không tạo sẵn thư mục đầu ra. Nếu hai bộ chia đã đủ, bỏ qua bước chia và chạy `--check-only`. Nếu chỉ thiếu một bộ, chạy riêng lệnh tạo bộ còn thiếu. |
| Không tìm thấy `random/summary.json` hoặc `temporal/summary.json` | Kiểm tra đúng seed và đường dẫn `--splits`. Nó phải chứa cả hai thư mục con. |
| Sai checksum, ID hoặc quy tắc lọc | Tạo lại cả hai bộ chia từ cùng nguồn vào thư mục mới. Không sửa tay CSV hay JSON. Tránh tách validation hoặc calibration với bản Random và B0 này. |
| Máy thiếu RAM, chạy dở, chưa có `summary.json` | Đóng ứng dụng nặng, chạy tuần tự. Có thể thử `--model svm` hoặc `--model mlp` với đầu ra riêng. Mục 5.2 cần cả hai model cùng một thư mục từ lượt `--model both`. |
| Ô AUT24 của D1 trống | Xem `aut24_months` trong `summary.json`. Nếu chưa chọn cửa sổ, làm theo mục 4.2. Nếu đã chọn, kiểm tra F1 bị thiếu ở các tháng đó. |

### Tách môi trường khi lỡ dùng hai bản Python chung thư mục

Chỉ dùng khối dưới nếu môi trường cũ gặp lỗi phiên bản. Nó giữ nguyên thư mục cũ. Sau đó chạy lại 2B và dùng đường dẫn mới khi mở terminal khác.

```powershell
if (Test-Path -LiteralPath '.venv-baselines-312') { throw 'Thu muc nay da ton tai. Kiem tra truoc khi dung lai.' }
py -3.12 -m venv .venv-baselines-312
if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc moi truong' }
$pythonBaseline = '.\.venv-baselines-312\Scripts\python.exe'
& $pythonBaseline -m pip install --only-binary=:all: -r requirements-baselines.txt
```

### Chạy lại khi chỉ muốn đổi số epoch

Nếu dữ liệu, seed và quy tắc chia vẫn giữ nguyên, dùng lại tập chia và chọn đầu ra mới. Ví dụ chạy lại D2 với 25 epoch sau khi đã qua 3.2.

```powershell
& $pythonBaseline src/baselines/b0_no_update.py --dataset D2 --seed 42 --model both --epochs 25 --output results/metrics/b0/D2_s42_e25_v2
```

Khi đổi seed, tỷ lệ test hoặc quy tắc lọc, dùng bộ chia phù hợp với cấu hình mới. Lưu riêng mọi lần chạy dở để phân biệt với lần đã có `summary.json` hoàn chỉnh.

## 9. Bàn giao Random và B0

- [ ] Giữ cả hai bộ chia `random/` và `temporal/`, gồm CSV, `summary.json`, `checksums.json` và `temporal/plans.json`. Các file này cho phép truy lại mẫu đã dùng.
- [ ] Mỗi lượt đủ hai mô hình có sáu file đầu ra. Kiểm tra số dòng và bốn dòng `OK` cho mỗi cặp D2, D1 ở cùng seed.
- [ ] Lưu bảng tổng hợp, phiên bản mã, seed, tỷ lệ chia, chính sách lọc, số epoch, thời gian huấn luyện và cửa sổ AUT24. Phân biệt rõ lượt thử với lượt chính thức.
- [ ] Chuẩn bị bảng F1 Random, AUT24 và Gap24 theo dataset và mô hình. Dùng `metrics.csv` để vẽ F1 từng tháng và chỉ ra giai đoạn giảm mạnh.
- [ ] Sao lưu kết quả ở nơi nhóm thống nhất. Git bỏ qua `results/metrics/b0/` và `results/metrics/b1/` nên chỉ đẩy mã lên Git sẽ không lưu các CSV và JSON trong đó. Không cần sao chép thư mục môi trường Python.
- [ ] Giữ `temporal/plans.json` cùng các tập test từng tháng cho [B1](B1_RETRAINING.md).

**Tra cứu trong dự án** — [Bộ chia dữ liệu](../docs/DATA_SPLITTING.md) · [Chương trình Random và B0](../src/baselines/b0_no_update.py) · [Thư viện](../requirements-baselines.txt) · [Hàm tính chỉ số](../driftlab/metrics.py)
