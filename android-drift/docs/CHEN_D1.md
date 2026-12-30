# Tái lập Chen trên D1 cho Review 1

**Mở [báo cáo PDF](Chen_D1_Review1.pdf) để trình bày, [bảng Excel](../results/v2/chen_replication_D1/Chen_D1.xlsx) để tra từng tháng hoặc [hồ sơ thí nghiệm](../results/v2/chen_replication_D1/README.md) để kiểm tra số liệu.** Bốn [biểu đồ PNG](../results/figures/chen_replication_D1/) dùng được trực tiếp trong slide.

## 1. Kiểm tra kết quả đã lưu trong vài giây

Nếu nhận gói ZIP, giải nén và mở PowerShell trong thư mục `android-drift` của gói. Nếu dùng kho Git, mở PowerShell ở thư mục `android-drift` của dự án. Tất cả lệnh dưới đây đều chạy từ thư mục này, trừ bước clone. Python 3.10 trở lên có thể kiểm tra bằng thư viện chuẩn. Ví dụ dưới đây dùng Python 3.12 trên Windows.

```powershell
py -3.12 .\scripts\verify_chen_d1.py
```

Kết quả mong đợi là `Verified 72 test months, 71 updates, 14200 labels and 7350 epochs.` Sau đó chương trình in F1, FNR, FPR và thời gian. Lệnh này không cần GPU, tải dữ liệu hay mã nguồn Chen. Trên Linux hoặc macOS có thể dùng `python3 scripts/verify_chen_d1.py`.

Chương trình kiểm tra SHA-256 của 10 tệp gốc, tham số, thứ tự tháng, chỉ số mẫu, số epoch và thời gian. Chương trình tính lại F1, FNR và FPR từ TP, TN, FP, FN rồi đối chiếu với các bảng đã lưu. Nếu báo lỗi, kiểm tra tên tệp trong thông báo và lấy lại bản gốc trước khi dùng số liệu. Không cập nhật danh sách SHA-256 để bỏ qua lỗi.

## 2. Chuẩn bị máy nếu cần huấn luyện lại

Phần này dành cho Windows, GPU NVIDIA, Git LFS và Python Launcher có Python 3.12. Gói ZIP báo cáo không kèm D1, trọng số hay thư viện cài sẵn. Nếu đã có kho dự án, hãy dùng nhánh chứa cả hai script trong `android-drift/scripts/`. Sau khi nhóm gộp kết quả Chen vào `main`, có thể chạy trực tiếp trên `main`.

**Máy mới** mở PowerShell tại thư mục cha muốn lưu dự án. Bỏ qua khối này nếu đã có kho. Lệnh dưới đây ưu tiên bản trên `main` và chuyển sang nhánh Chen nếu `main` chưa có hướng dẫn này.

```powershell
git lfs install
git clone https://github.com/41r3in4/CapStone_IA_SP28.git
Set-Location .\CapStone_IA_SP28
git switch main
if (-not (Test-Path .\android-drift\docs\CHEN_D1.md)) {
    git switch --track origin/review1/chen-d1-replication
}
git lfs pull --include="android-drift/data/gen_apigraph_drebin/*.npz"
Set-Location .\android-drift
```

**Mã nguồn tác giả.** Nếu thư mục đã có, kiểm tra commit và mọi thay đổi cục bộ trước khi chuyển phiên bản. Dừng nếu Git báo lỗi. Mã nguồn tác giả nằm trong `vendor/` và không đi kèm bản clone của nhóm.

```powershell
if (-not (Test-Path .\vendor\active-learning)) {
    git -c core.longpaths=true clone https://github.com/wagner-group/active-learning.git vendor/active-learning
}
git -C vendor/active-learning status --short
git -C vendor/active-learning -c core.longpaths=true checkout --detach b73e89f687679dead5c0c76bfd4bba4d7f3e25d8
nvidia-smi
py -0p
```

**Môi trường riêng.** Chạy lần lượt, chỉ tiếp tục khi lệnh trước thành công. Lệnh setup dùng uv trong `.venv-chen-bootstrap` để tạo Python 3.10 trong `.venv-chen-original`. Môi trường này dùng PyTorch 1.12.1+cu113, NumPy 1.23.5 và pytorch-metric-learning 1.7.2. Giữ riêng môi trường B0 V2 vì phiên bản phụ thuộc khác. Xem [phiên bản thư viện đã dùng](../results/v2/chen_replication_D1/raw/packages.txt).

```powershell
py -3.12 .\scripts\chen_d1.py setup
py -3.12 .\scripts\chen_d1.py check
```

Chờ hai dòng `OK: Chen b73e89f` và `CUDA OK`. Nếu lỗi `BadZipFile`, kiểm tra Git LFS đã tải đủ tệp thật. Nếu thiếu CUDA, kiểm tra `nvidia-smi`, driver và GPU số 0. Không thay đổi batch size khi muốn so sánh trực tiếp với cấu hình gốc.

## 3. Chạy thử rồi chạy đủ 72 tháng

```powershell
py -3.12 .\scripts\chen_d1.py smoke
```

Chạy thử phải hoàn thành 2 tháng, 1 lần cập nhật và 200 nhãn. Chỉ dùng để kiểm tra môi trường. Sau đó cắm nguồn, tắt chế độ ngủ và tránh chạy thêm tác vụ GPU. Máy tham chiếu mất khoảng 6 giờ 26 phút cho lượt đầy đủ. Tốc độ thay đổi theo phần cứng và tải hệ thống.

```powershell
py -3.12 .\scripts\chen_d1.py full
```

Script in đường dẫn `Output` và tạo thư mục `runs/chen/full-YYMMDD-HHMMSS/` mới. Mỗi lần chạy tự sao chép các NPZ vào thư mục riêng. Dùng PowerShell thứ hai từ `android-drift` để xem tiến độ. Kiểm tra đúng tên thư mục nếu có nhiều lượt chạy.

```powershell
$run = Get-ChildItem -Path .\runs\chen -Directory -Filter 'full-*' |
    Sort-Object Name -Descending | Select-Object -First 1
$run.FullName
Get-Content -LiteralPath (Join-Path $run.FullName 'chen.log') -Tail 8 -Wait
```

Nhấn Ctrl+C ở **cửa sổ xem log** để ngừng theo dõi. Nếu ngắt tiến trình huấn luyện, script không tự tiếp tục từ tháng cuối. Giữ lại log để chẩn đoán, chạy lại vào thư mục mới. Không nối dữ liệu của hai lượt khác nhau.

## 4. Nghiệm thu và bàn giao

Trong cửa sổ đã đặt biến `$run`, chạy sau khi tiến trình kết thúc.

```powershell
Get-Content -LiteralPath (Join-Path $run.FullName 'summary.json')
py -3.12 .\scripts\verify_chen_d1.py $run.FullName --export (Join-Path $run.FullName 'tables')
```

Thư mục `tables` phải chưa tồn tại. Bỏ đối số `--export` và đường dẫn theo sau nếu chỉ kiểm tra. Nếu lượt đầy đủ đã có dòng `time elapsed` nhưng thiếu summary, dùng `py -3.12 .\scripts\chen_d1.py report $run.FullName` để tính lại từ log và CSV trong thư mục chạy. Lệnh report ghi lại summary và monthly_f1, chỉ dùng trên bản làm việc.

- Đối chiếu `mean_monthly_F1_pct` với 92,72% và `within_2pp` với ngưỡng ±2 điểm phần trăm. Lệnh xác minh thành công cho biết dữ liệu hợp lệ. Đọc riêng `within_2pp` để kết luận về F1.
- Khi chia sẻ lượt mới, đặt mã lượt chạy, cấu hình máy và phiên bản mã nguồn trong báo cáo. Giữ các tệp CSV, log, JSON và packages.txt. Lưu mỗi lần vào thư mục riêng, tránh ghi đè bằng chứng của lần trước. Git bỏ qua `runs/`.
- Không gắn seed 42 của B0 vào thí nghiệm này. Lệnh gốc không chỉ định seed. Một lần chạy chưa cho biết biến thiên giữa các lần huấn luyện.
- Khi lập Bảng 7, tách cập nhật encoder khỏi toàn chu kỳ, ghi rõ đơn vị và giữ hai tháng chạy chậm. Đo D2 và D3 riêng.

[Mã Chen tại commit đã dùng](https://github.com/wagner-group/active-learning/tree/b73e89f687679dead5c0c76bfd4bba4d7f3e25d8) · [Bảng 3, USENIX Security 2023](https://www.usenix.org/system/files/usenixsecurity23-chen-yizheng.pdf#page=10) · [Bản cài PyTorch cũ](https://pytorch.org/get-started/previous-versions/#v1121)
