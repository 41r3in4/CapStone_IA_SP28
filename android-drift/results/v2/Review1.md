# RQ1 sơ bộ · V2 · seed 42

D1 dùng năm 2012, D2 dùng năm 2019. Sau khi tách calibration, mỗi phương pháp học trên 14.112 mẫu D1 hoặc 18.908 mẫu D2. Sáu tháng tiếp theo dành cho validation. Monitoring chiếm 10% mỗi tháng test theo lớp. Đã đối chiếu ID dự đoán với manifest, không có ID ngoài tập test tương ứng.

| Dữ liệu | Backend | Random F1 | B0 AUT(F1) | AUT(FNR) | AUT(FPR) | Chênh lệch | Khoảng 95% có điều kiện |
|---|---|---:|---:|---:|---:|---:|---|
| D1 | LinearSVC | 84.72% | 61.50% | 42.36% | 2.14% | 23.22 điểm % | 19.72% – 27.34% |
| D2 | SGDClassifier | 84.08% | 29.29% | 69.14% | 3.89% | 54.79 điểm % | 49.47% – 60.56% |

![F1 theo tháng](rq1.svg)

Đường xanh là F1 từng tháng của B0. Đường cam đứt nét là F1 của một lần chia Random. Mức giảm lớn hơn trên D2, đi kèm tỷ lệ bỏ sót cao hơn. Hai tập dùng backend khác nhau. Chênh lệch cũng chịu ảnh hưởng bởi cách gộp F1 và phân bố lớp, chưa thể quy toàn bộ cho drift.

Stationary bootstrap dùng 10.000 lần lấy mẫu lại chuỗi F1 tháng, độ dài khối trung bình 3 tháng, cố định Random F1. Khoảng này chưa tính biến thiên qua seed hoặc huấn luyện lại, chưa đủ kết luận H1.

Đã chạy lại [SVM D1](D1_svm_verified/summary.json) và [SVM D2](D2_svm_verified/summary.json). Mọi nhãn dự đoán đều khớp lần trước khi bổ sung điểm quyết định. Các tập Random và B0 có đúng danh sách ID test.

## Kiểm tra Chen trên CPU

Một epoch cho F1 bằng 0 ở cả hai bộ. Với 10 epoch trên D1, Random F1 đạt 72,13% nhưng B0 AUT(F1) vẫn bằng 0. Trong [lượt 25 epoch trên D1](D1_chen_s42_e25/summary.json), recall trên các batch huấn luyện của B0 bằng 0 từ epoch 2 đến 10, tăng lên 45,51% ở epoch 11. Tại epoch 25, ngưỡng vẫn là 0,5. F1 validation là 84,09%, F1 Random 87,34%, AUT(F1) B0 61,44%, AUT(FNR) 45,36% và AUT(FPR) 1,54%. Đây là lượt chẩn đoán được thực hiện sau khi xem kết quả test ở epoch 10. D2 mới thử một epoch. Chưa chạy 250 epoch hoặc tái lập active learning 72 tháng. Không dùng các lượt thử để kết luận về Chen.

## Giới hạn dữ liệu

- D1 còn 161.153/320.315 mẫu. D2 còn 47.928/100.054. D2 nhiều hơn proposal một dòng, chưa xác định nguyên nhân. Quy tắc giữ vector đầu tiên độc lập với nhãn. File gộp năm đầu chỉ có thứ tự dòng.
- D3 có 24 file Parquet. Đã kiểm tra 36 tháng 2021–2023, không thấy hash trùng trong giai đoạn này. Đã đối chiếu 221.925 mẫu qua SHA-256 với metadata.csv, không thiếu hoặc trùng khóa, nhãn và tháng đều khớp cột added. Cần xác minh ý nghĩa nghiệp vụ của added và giai đoạn dùng để lọc phương sai. Malware tăng từ 201 tháng 10 lên 3.281 tháng 11/2023, nên kiểm tra nguồn trước khi diễn giải.
- Xem [hướng dẫn](../../docs/V2.md) và [bảng số liệu](rq1.csv). Từng thư mục chạy có metrics.csv, predictions.csv và summary.json.
