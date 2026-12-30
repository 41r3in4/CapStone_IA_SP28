# Tái lập Chen trên APIGraph D1

**Lượt full-261230-072522 đạt ngưỡng tái lập F1 của MT1.** Trung bình 72 tháng đạt 92,19%, thấp hơn công bố 0,53 điểm phần trăm. Ngưỡng chấp nhận theo mục 3.2 của đề cương V2 là 90,72% đến 94,72%. Cần lưu ý tỷ lệ bỏ sót cao hơn công bố 1,21 điểm phần trăm.

[Báo cáo PDF](../../../docs/Chen_D1_Review1.pdf) · [Bảng tính](Chen_D1.xlsx) · [Hướng dẫn thành viên](../../../docs/CHEN_D1.md) · [Biểu đồ PNG](../../figures/chen_replication_D1/)

## Hiệu năng

| Trung bình tháng | Chen và cộng sự | Nhóm | Nhóm trừ công bố (điểm %) |
|---|---:|---:|---:|
| F1 | 92,72% | 92,19% | −0,53 |
| FNR, tỷ lệ bỏ sót | 9,42% | 10,63% | +1,21 |
| FPR, tỷ lệ báo nhầm | 0,48% | 0,44% | −0,04 |

Nguồn so sánh là [Chen, Ding và Wagner, USENIX Security 2023, Bảng 3](https://www.usenix.org/system/files/usenixsecurity23-chen-yizheng.pdf#page=10), hàng Enc + MLP với Pseudo Loss, APIGraph, ngân sách 200 mẫu. Nhóm áp dụng ngưỡng ±2 điểm cho F1 trung bình. FNR và FPR được báo cáo riêng.

![F1 trong 72 tháng](../../figures/chen_replication_D1/f1.png)

Nhóm tính F1 = 2TP / (2TP + FP + FN), FNR = FN / (TP + FN) và FPR = FP / (TN + FP) cho từng tháng từ [số đếm gốc](raw/chen_stat.csv), sau đó lấy trung bình cộng với trọng số mỗi tháng bằng nhau. Bỏ dòng 2012-12 vì đó là lần đánh giá trên tập huấn luyện. Tháng 07/2014 có F1 thấp nhất (81,84%) và 143 trường hợp bỏ sót trong 499 mẫu độc hại. Tháng 12/2018 có F1 cao nhất (97,45%).

## Giao thức

- Nhóm dùng 73 tệp NPZ gốc của D1. Dữ liệu đầu vào năm 2012 có 30.533 mẫu. Mã Chen loại 36 mẫu thuộc họ chỉ xuất hiện một lần trước bước huấn luyện đầu tiên, còn 30.497 mẫu. Nhóm không áp dụng quy tắc loại trùng vector của B0 V2.
- Huấn luyện ban đầu 250 epoch với SGD, tốc độ học 0,003 và batch 1.024. Mỗi tháng, mô hình đánh giá trước khi cập nhật. Từ 01/2013 đến 11/2018, mỗi tháng chọn 200 mẫu theo pseudo-loss rồi tiếp tục học 100 epoch bằng Adam với tốc độ 0,00015. Tháng 12/2018 chỉ đánh giá.
- Tổng cộng 289.782 mẫu kiểm thử, 71 lượt cập nhật, 14.200 truy vấn và 7.350 epoch. Lệnh chạy không đặt seed cụ thể. Một lần chạy chưa cho biết độ biến thiên giữa các seed. Kết quả này không dùng để kết luận H1 về B0 tĩnh.
- [Cấu hình](raw/run.json) ghi đường dẫn gốc trên máy thực nghiệm. Dùng [script của nhóm](../../../scripts/chen_d1.py) trên máy mới để tự xác định đường dẫn. [Mã tác giả](https://github.com/wagner-group/active-learning/tree/b73e89f687679dead5c0c76bfd4bba4d7f3e25d8) và [thư viện](raw/packages.txt) tương ứng với lượt này.

## Thời gian thực đo

Ngày 30/12/2026, NVIDIA GeForce RTX 3050 Ti Laptop GPU 4 GB, PyTorch 1.12.1+cu113. Tổng thời gian theo đồng hồ của chương trình gốc là **6 giờ 25 phút 36 giây**. Các thời lượng bên dưới lấy từ [nhật ký](raw/chen.log), tính bằng giây, làm tròn tới hai chữ số.

| Phạm vi | Số lần | Trung bình | Trung vị | Nhỏ nhất | Lớn nhất | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| Huấn luyện đầu | 1 | 355,67 | 355,67 | 355,67 | 355,67 | 355,67 |
| Cập nhật encoder | 71 | 268,20 | 184,26 | 150,08 | 2.871,97 | 19.042,04 |
| Chu kỳ gồm cập nhật | 71 | 320,83 | 225,23 | 169,29 | 2.939,05 | 22.779,00 |

Chu kỳ đo từ dòng `Testing on` của tháng hiện tại đến dòng tương ứng của tháng sau. Nó bao gồm đánh giá, chọn mẫu, cập nhật và các thao tác liên quan. Không cộng thời gian cập nhật vào tổng thời gian chu kỳ. Nhật ký đo thời gian thực trôi qua, bao gồm khoảng chờ, không đo số giây GPU bận.

| Tháng dữ liệu | Cập nhật encoder (giây) | Phần còn lại (giây) | Chu kỳ (giây) |
|---|---:|---:|---:|
| 06/2018 | 2.871,97 | 67,08 | 2.939,05 |
| 07/2018 | 1.782,25 | 1.128,45 | 2.910,70 |

Tháng 06/2018 chậm chủ yếu khi huấn luyện. Tháng 07/2018 còn có khoảng 18 phút 28 giây từ khi truy vấn KDTree xong đến khi ghi nhận đã thêm 200 mẫu. Nhật ký chưa xác định nguyên nhân. Nhóm giữ cả hai lượt trong thống kê. Dùng 268,20 giây nếu Bảng 7 tính riêng bước huấn luyện cập nhật và 320,83 giây nếu dự trù cả chu kỳ Chen D1. Hai con số không thay thế phép đo trên D2, D3 hoặc cấu hình khác.

## Tệp đi kèm

- [monthly.csv](monthly.csv) chứa 72 tháng, số đếm, tỷ lệ dạng 0–1, số nhãn và thời gian tính bằng giây. Hai ô thời gian cuối để trống vì tháng cuối không cập nhật.
- [comparison.csv](comparison.csv) dùng phần trăm và điểm phần trăm. [timing.json](timing.json) chứa thời lượng ở độ chính xác gốc.
- [raw/](raw/) giữ nguyên 10 tệp đầu ra của chương trình và script. Các bảng `chen*.csv` phân cách bằng tab. [chen_sample.csv](raw/chen_sample.csv) dùng chỉ số trong từng tháng. Dữ liệu NPZ, môi trường và trọng số nằm ngoài gói báo cáo.
- [raw.sha256](raw.sha256) lưu mã kiểm tra 10 tệp gốc. Từ `android-drift`, chạy `py -3.12 scripts/verify_chen_d1.py` để kiểm tra tệp và tính lại số liệu mà không cần GPU.
