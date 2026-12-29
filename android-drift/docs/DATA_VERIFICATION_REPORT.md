# Báo cáo xác minh dữ liệu và các hạn chế của bộ dữ liệu (D1, D2, D3)

**Đề tài:** IA27SP-08 — *Phát hiện mã độc Android thích ứng với trôi dạt khái niệm bằng học chủ động và học liên tục*  
**Giai đoạn:** Chuẩn bị / Review 1 (Mục 6.2 & Mục 6.3 đề cương tháng 12/2026)  
**Ngày lập báo cáo:** 29/12/2026  

---

## 1. Tóm tắt kết quả xác minh 4 điểm bắt buộc (Mục 6.2)

| Hạng mục (Mục 6.2) | Trạng thái | Kết quả xác minh & Quyết định xử lý |
| :--- | :---: | :--- |
| **(a) Nhãn họ mã độc trên D1, D2** | **Đạt** | Cả D1 (`gen_apigraph_drebin`) và D2 (`gen_androzoo_drebin`) đều có sẵn mảng `y_mal_family` khớp 100% số lượng mã độc và tệp ánh xạ `family_idx.json`. **Không cần** dùng phương án dự phòng AVClass2/VirusTotal. |
| **(b) Loại dấu thời gian của LAMDA (D3)** | **Đạt** | Trường `year_month` trong `metadata.csv` lấy trực tiếp từ cột **`added`** của AndroZoo (`latest_with-added-date.csv.gz`, thời điểm APK được nạp vào kho AndroZoo), **không dùng `dex_date`**. Ghi nhận hạn chế *batch ingestion* (Mục 4.2). |
| **(c) Bước lọc phương sai của LAMDA có dùng dữ liệu tương lai** | **Đã xác minh (Có rò rỉ nhẹ – ghi nhận hạn chế)** | Kiểm tra trực tiếp mã nguồn gốc `IQSeC-Lab/LAMDA/code/section_3_LAMDA_creation/vectorization_npz_creation.py`: từ điển (`build_vocabulary`) và `VarianceThreshold` được `fit_transform()` trên tập gộp `X_train` của **tất cả 12 năm (2013–2025)**. Đây là bước lọc không giám sát (không dùng nhãn `y`), nhưng có sử dụng phân bố đặc trưng các năm tương lai. Do HuggingFace không công bố đặc trưng thô trước chọn lọc, nhóm áp dụng đúng Mục 6.2(c) & Bảng 12: **nêu rõ đây là hạn chế cố hữu của D3**, lọc bỏ thêm các đặc trưng hằng số trên tập huấn luyện 2021, và giữ toàn bộ kết luận khẳng định `H1–H4` dựa trên D1, D2. |
| **(d) Số mã độc từng tháng năm 2023 của D3** | **Đạt (kèm lưu ý)** | Ở ngưỡng mặc định `vt_count >= 4`, tất cả 12 tháng năm 2023 đều có từ **147 đến 3.281 mã độc/tháng** (đủ để ước lượng F1 theo tháng). Tuy nhiên, ở ngưỡng độ nhạy `vt_count >= 15`, nhiều tháng chỉ còn **9–49 mã độc** (và đầu 2022 chỉ còn 4–6 mẫu) $\rightarrow$ áp dụng gộp theo **quý** cho phân tích độ nhạy ở ngưỡng 15 (Bảng 12). |

---

## 2. Thống kê tổng quan thực đo trên D1, D2 và D3

Toàn bộ số liệu dưới đây được kiểm đếm trực tiếp từ các tệp đặc trưng trong thư mục `android-drift/data/`:

| Chỉ tiêu | D1 – APIGraph (`gen_apigraph_drebin`) | D2 – AndroZoo (`gen_androzoo_drebin`) | D3 – LAMDA (`2021–2023`, trước lấy mẫu) |
| :--- | ---: | ---: | ---: |
| **Giai đoạn** | 2012–2018 (73 tệp `.npz`) | 2019–2021 (25 tệp `.npz`) | 2021–2023 (gộp train + test) |
| **Tổng số mẫu thực tế** | **320.315** | **100.054** *(+1 so với đề cương)* | **221.925** |
| **Số mẫu độc hại (Malware)** | 30.804 (9,62%) | **10.201** (10,20%) | 85.167 (38,38%) |
| **Số mẫu lành tính (Benign)** | 289.511 (90,38%) | 89.853 (89,80%) | 136.758 (61,62%) |
| **Số chiều đặc trưng** | 1.159 | 16.978 | 4.561 (`VarianceThreshold=0.001`) |
| **Nhãn họ mã độc** | `y_mal_family` (30.804 mẫu; 484 họ) | `y_mal_family` (10.201 mẫu; 167 họ) | `family` (AVClass2; gồm nhiều `SINGLETON`) |
| **Ngưỡng VirusTotal** | Theo tập gốc (15 động cơ theo [15]) | > 15 động cơ | $\ge 4$ động cơ (31.862 mẫu $\ge 10$; 16.481 mẫu $\ge 15$) |
| **Loại dấu thời gian** | Theo gói Chen et al. [10] | Theo gói Chen et al. [10] | `added` (AndroZoo ingestion date) |
| **Vector đặc trưng trùng lặp** | **159.162 (49,69%)** | **52.126 (52,10%)** | **43.005 (19,38%)** |

### 2.1. Giải thích sai lệch 1 mẫu trên D2 so với Bảng 3 đề cương
* Bảng 3 đề cương ghi D2 có `10.200` mã độc và `89.853` ứng dụng lành tính (tổng `100.053`), trích theo số liệu công bố trong bài báo gốc của Chen và cộng sự [10].
* Khi kiểm đếm thực tế toàn bộ 25 tệp `*_selected.npz` trong gói dữ liệu tác giả phát hành trên GitHub (`gen_androzoo_drebin`), số lượng thực tế là **10.201 mã độc** và **89.853 ứng dụng lành tính** (tổng **100.054 mẫu** — nhiều hơn đúng **1 mẫu mã độc**).
* Tương tự trường hợp D1 (`320.315` mẫu thực tế so với `322.594` mẫu trong bài báo APIGraph gốc đã nêu ở Mục 6.2), nhóm **báo cáo và thực nghiệm theo số liệu thực tế của gói dữ liệu đã tải (`10.201 / 89.853`)** và giữ nguyên mã băm kiểm chứng.

### 2.2. Ghi chú kỹ thuật về cấu trúc `y_mal_family` trên D1, D2
* Trong các tệp `.npz` của D1 và D2, mảng `y_mal_family` chỉ có độ dài bằng **số mẫu độc hại** trong tệp đó (không chứa phần tử cho mẫu lành tính). Khi nạp vào bộ huấn luyện mất mát tương phản phân cấp $\mathcal{L}_{\text{HiCon}}$, cần ánh xạ chính xác `y_mal_family` vào các chỉ số thỏa mãn `y_train > 0` và gán nhãn họ mặc định cho lớp lành tính.

### 2.3. Tỉ lệ trùng lặp vector đặc trưng rất cao trên D1 và D2
* Gần một nửa số mẫu của D1 (**49,69%**) và D2 (**52,10%**) có vector đặc trưng giống hệt mẫu xuất hiện trước đó (phù hợp với phát hiện của Molina-Coronado và cs. [7]).
* **Quy tắc xử lý (Bảng 4):**
  * Phép tái lập **MT1** (so sánh với F1 = 92,72% của Chen và cs.) chạy trên **dữ liệu gốc chưa loại trùng** để khớp thiết lập gốc.
  * Toàn bộ thí nghiệm chính (giai thừa $S \times U$, C1–C4, C3-khóa, ablation) chạy trên **dữ liệu đã loại trùng theo quy tắc giữ lần xuất hiện sớm nhất** của mỗi vector đặc trưng.

---

## 3. Phân bố chi tiết theo tháng của D3 (LAMDA 2021–2023)

Bảng dưới đây tổng hợp số mẫu thực tế của lát cắt 2021–2023 sau khi gộp `train` và `test` của `Baseline` (`221.925` mẫu):

| Tháng | Benign | Malware (`VT ≥ 4`) | Tỉ lệ Malware (%) | Malware (`VT ≥ 15`) | Ghi chú |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 2021-01 | 3.140 | 556 | 15,04% | 25 | Train đầu (2021) |
| 2021-02 | 2.365 | 336 | 12,44% | 14 | Train đầu |
| 2021-03 | 3.992 | 664 | 14,26% | 15 | Train đầu |
| 2021-04 | 3.876 | 643 | 14,23% | 26 | Train đầu |
| 2021-05 | 3.721 | 565 | 13,18% | 25 | Train đầu |
| 2021-06 | 3.677 | 520 | 12,39% | 33 | Train đầu |
| 2021-07 | 3.725 | 563 | 13,13% | 24 | Train đầu |
| 2021-08 | 4.408 | 564 | 11,34% | 32 | Train đầu |
| 2021-09 | 3.937 | 471 | 10,69% | 71 | Train đầu |
| 2021-10 | 4.192 | 410 | 8,91% | 46 | Train đầu |
| **2021-11** | 4.284 | **21.976** | **83,69%** | 1.834 | **Đột biến (batch ingestion)** |
| **2021-12** | 4.211 | **8.359** | **66,50%** | 236 | **Đột biến (batch ingestion)** |
| 2022-01 | 3.491 | 420 | 10,74% | **4** | Test; `VT≥15` quá ít |
| 2022-02 | 3.409 | 229 | 6,29% | **6** | Test; <10% tự nhiên |
| 2022-03 | 3.810 | 128 | **3,25%** | **4** | Test; <10% tự nhiên |
| **2022-04** | 4.182 | **21.040** | **83,42%** | 6.582 | **Đột biến (batch ingestion)** |
| **2022-05** | 3.368 | **9.068** | **72,92%** | 3.017 | **Đột biến (batch ingestion)** |
| 2022-06 | 4.347 | 1.617 | 27,11% | 518 | Test |
| 2022-07 | 3.533 | 997 | 22,01% | 273 | Test |
| **2022-08** | 3.227 | **7.251** | **69,20%** | 2.729 | **Đột biến (batch ingestion)** |
| 2022-09 | 3.510 | 156 | 4,26% | 15 | Test; <10% tự nhiên |
| 2022-10 | 3.834 | 378 | 8,97% | 17 | Test; <10% tự nhiên |
| 2022-11 | 3.870 | 250 | 6,07% | 21 | Test; <10% tự nhiên |
| 2022-12 | 4.187 | **114** | **2,65%** | 11 | Test; thấp nhất ở `VT≥4` |
| 2023-01 | 5.026 | 291 | 5,47% | 49 | Test; <10% tự nhiên |
| 2023-02 | 4.713 | 462 | 8,93% | 45 | Test; <10% tự nhiên |
| 2023-03 | 5.313 | 286 | 5,11% | 16 | Test; <10% tự nhiên |
| 2023-04 | 3.183 | 195 | 5,77% | 12 | Test; <10% tự nhiên |
| 2023-05 | 2.224 | 253 | 10,21% | 25 | Test |
| 2023-06 | 2.348 | 195 | 7,67% | 17 | Test; <10% tự nhiên |
| 2023-07 | 2.737 | 188 | 6,43% | **9** | Test; `VT≥15` quá ít |
| 2023-08 | 2.687 | **147** | 5,19% | 19 | Test; thấp nhất 2023 |
| 2023-09 | 2.915 | 168 | 5,45% | 12 | Test |
| 2023-10 | 3.644 | 201 | 5,23% | 11 | Test |
| **2023-11** | 5.306 | **3.281** | **38,21%** | 210 | **Đột biến (batch ingestion)** |
| **2023-12** | 6.366 | **2.225** | **25,90%** | 478 | **Đột biến (batch ingestion)** |

---

## 4. Phân tích bất thường & Danh mục hạn chế của dữ liệu

### 4.1. Nguyên nhân bất thường tăng đột biến mã độc tháng 11–12/2023 trên D3
Số lượng mã độc trên D3 tăng gấp **11–16 lần** từ tháng 09–10/2023 sang tháng 11–12/2023:
* `2023-09`: **168** mã độc (top họ: `hiddad`: 20, `fakeapp`: 3, `traca`: 2, `spyagent`: 2; trung vị `vt_count` = 5,0).
* `2023-10`: **201** mã độc (top họ: `hiddad`: 13, `fakeapp`: 4, `blacklister`: 4, `kreditspy`: 4; trung vị `vt_count` = 5,0).
* `2023-11`: **3.281** mã độc (top họ: **`frupi`: 98, `smsreg`: 28, `dowgin`: 21, `hiddad`: 21, `youmi`: 17**; trung vị `vt_count` = 6,0).
* `2023-12`: **2.225** mã độc (top họ: **`smsreg`: 130, `airpush`: 55, `dowgin`: 50, `inmobi`: 48, `andreed`: 42**; trung vị `vt_count` = 7,0).

**Kết luận nguyên nhân:**
* Các họ chiếm tỉ trọng lớn trong đợt đột biến 11–12/2023 (`airpush`, `dowgin`, `youmi`, `inmobi`, `smsreg`) đều là **các họ adware/malware cũ (phổ biến từ giai đoạn 2013–2018)**, không phải chiến dịch mã độc mới bùng phát vào cuối năm 2023.
* Hiện tượng này bắt nguồn trực tiếp từ bản chất của cột **`added`** trên AndroZoo: khi AndroZoo thu thập và nạp hàng loạt một lô kho ứng dụng cũ (*batch ingestion*), toàn bộ lô đó nhận mốc `year_month` tại tháng nạp (tương tự cũng quan sát thấy ở `2021-11`: 21.976 mẫu, `2022-04`: 21.040 mẫu, `2022-08`: 7.251 mẫu).

### 4.2. Tổng hợp các hạn chế cần ghi nhận trong khóa luận (Bảng 4)
1. **Rò rỉ không giám sát ở bước chọn đặc trưng của LAMDA (D3):** `VarianceThreshold(0.001)` của LAMDA được `fit()` trên tập `X_train` gộp 2013–2025. Do không có đặc trưng thô trên HuggingFace, nhóm ghi nhận đây là hạn chế của D3; mọi kiểm định giả thuyết chính (`H1–H4`) dựa trên D1, D2 (vốn chỉ chọn đặc trưng trên năm huấn luyện đầu tiên), còn D3 dùng để kiểm tra tính tổng quát.
2. **Hiệu ứng nạp theo lô (*batch ingestion*) của dấu thời gian `added` trên D3:** Làm biến động mạnh số lượng mã độc giữa các tháng và có thể đưa mẫu mã độc cũ vào tháng mới. Khi lấy mẫu D3 về tỉ lệ ~10% mã độc (Mục 6.2), các tháng có tỉ lệ tự nhiên trên 10% (như 11–12/2023, 04–05/2022) sẽ được giảm mẫu mã độc về 10%, còn các tháng có tỉ lệ tự nhiên dưới 10% (như `2022-03`: 3,25%; `2022-12`: 2,65%) được giữ nguyên toàn bộ mã độc (không giảm thêm mẫu lành tính để tránh mất mẫu đánh giá FPR) và báo cáo rõ tỉ lệ thực tế từng tháng.
3. **Độ nhạy ngưỡng VirusTotal trên D3 (`VT ≥ 15`):** Số mẫu mã độc theo tháng quá thấp ở nhiều tháng 2022–2023 (`4–19` mẫu/tháng), làm F1 và SR theo tháng dao động lớn $\rightarrow$ báo cáo độ nhạy ở ngưỡng 15 theo **quý** kèm khoảng tin cậy.
4. **Nguồn chợ ứng dụng không đồng nhất trên D1:** Mã độc và ứng dụng lành tính trên APIGraph lấy từ nguồn khác nhau (hạn chế đã nêu ở Bảng 4); kết luận được đối chiếu chéo trên D2 và D3 (cùng nguồn AndroZoo).
5. **Tỉ lệ trùng lặp đặc trưng cao trên D1 (49,69%) và D2 (52,10%):** Đã có cơ chế loại trùng theo lần xuất hiện sớm nhất cho thí nghiệm chính, tách biệt với bản gốc chưa loại trùng dùng cho phép tái lập MT1.
