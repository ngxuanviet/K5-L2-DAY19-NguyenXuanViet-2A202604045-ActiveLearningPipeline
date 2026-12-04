# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`, dùng chung cho mọi vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test: `car` 80, `truck` 5, `pedestrian` 15.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, công cụ gợi ý ảnh trải đều các đoạn ghi. Lý do: tôi giữ danh sách gợi ý để tập train đầu có nhiều tình huống khác nhau (giao lộ, đường thẳng, bóng râm, nắng gắt, chiều muộn) và có seed để lặp lại được. Hạn chế: vẫn có ảnh gần giống nhau, ví dụ `d19_007` và `d19_047` cùng cảnh xe kéo rơ-moóc, cách nhau hơn 3 giây.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) N/A, tôi áp dụng theo `docs/GUIDELINE.md`, không thêm quy ước riêng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.676 | 0.816 | 0.800 | 0.808 | 0.905 | 0.440 | 0.683 |
| round0 | 20 | 0.827 | 0.817 | 0.850 | 0.833 | 0.955 | 0.903 | 0.622 |
| round1 | 35 | 0.768 | 0.800 | 0.840 | 0.820 | 0.920 | 0.691 | 0.693 |
| round2 | 50 | 0.715 | 0.808 | 0.840 | 0.824 | 0.919 | 0.558 | 0.669 |

mAP50 cao nhất ở round0 rồi giảm dần ở round1 và round2, dù số ảnh train tăng. Cả ba model sau train vẫn cao hơn baseline. Phần giảm từ round0 đến round2 chủ yếu đến từ `truck` (0.903 → 0.558); `car` giảm nhẹ và `pedestrian` dao động trong khoảng 0.62–0.69.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 46 / 15 / 0 / 6 / 11 | `d19_288` (0.960): ngược nắng, lóa kính, nhiều xe nhỏ ở xa trong bóng cây. `d19_008` (0.953): giao lộ đông, xe che nhau, xe cắt ngang ở nhiều hướng |
| round2 | 15 / 15 | 33 / 6 / 4 / 1 / 4 | `d19_051` (0.918): rơ-moóc lớn, tối do ngược sáng, che xe kéo phía trước (guideline không gán rơ-moóc). `d19_188` (0.750): nắng chiều ám vàng, nhiều xe rất nhỏ ở xa |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model round2 so với baseline: mAP50 0.676 → 0.715; `car` 0.905 → 0.919 (+0.014); `truck` 0.440 → 0.558 (+0.118); `pedestrian` 0.683 → 0.669 (-0.014). Ở ngưỡng tin cậy 0.25, `car` đúng 68 → 72 box nhưng nhận nhầm 7 → 10; `truck` nhận nhầm 10 → 9; `pedestrian` giữ nguyên 7 đúng, 1 nhầm, 8 sót. Cải thiện so với baseline ở round2 nhỏ hơn nhiều so với round0 (mAP50 0.827).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất so với baseline nhưng vẫn có AP50 thấp nhất: tìm đủ 5/5 xe tải, nhưng có 9 box nhận nhầm (precision 0.357). Nhiều trường hợp là xe pickup: guideline xếp pickup vào `car`, còn model đoán `truck`, có thể do kiến thức từ COCO (pickup thuộc `truck`) và do `freeze=23` chỉ train lại đầu phát hiện. `pedestrian` không cải thiện: người nhỏ, bị che, và tập train chỉ có 14 box người (so với 128 `car` và 21 `truck`).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) (model round2)
  - Bỏ sót: `d19_266`, 3 người đi bộ ở quanh chiếc xe đang mở cốp không được phát hiện. Giả thuyết: người cúi hoặc bị che một phần, chồng lên xe, và ít ví dụ như vậy trong tập train.
  - Nhận nhầm: `d19_253`, người đang đạp xe bị đoán là `pedestrian` (0.44), trong khi guideline bỏ người đi xe đạp. Giả thuyết: model nhìn dáng người, chưa học được ngữ cảnh đang ngồi trên xe đạp.
  - Nhầm lớp: `d19_037`, `d19_184`, xe pickup (nhãn `car`) bị đoán `truck` với độ tin cậy khoảng 0.9. Ở `d19_084`, xe buýt (không gán) còn bị đoán `truck` (0.48).
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 lấy theo gợi ý ngẫu nhiên trải đều các đoạn ghi nên có cả cảnh thưa xe, dễ (ví dụ `d19_039` gần như đường trống). Ảnh model chọn thường khó hơn: lóa nắng, đông xe, vật nhỏ hoặc bị che (`d19_288`, `d19_008`, `d19_051`). Đổi lại, ảnh khó có thể không giống phân bố bộ test, và độ bất định cao không bảo đảm mAP tăng.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 5 box `truck` và 15 box `pedestrian`, nên đổi một vài box hoặc thứ hạng độ tin cậy đã làm AP thay đổi lớn, kéo theo mAP. Ảnh từ cùng ba đoạn ghi nên giống nhau và không đại diện cho điều kiện khác (đêm, mưa, khu vực khác). Mỗi vòng chỉ train một lần với một seed, và nhãn test do một người gán, nên không đủ để kết luận active learning tốt hơn hay kém hơn chọn ngẫu nhiên.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2, đủ số vòng bắt buộc; vòng 3 là tùy chọn. Nếu có thêm hai giờ, tôi sẽ: soát lại tính nhất quán `car`/`truck` (pickup, van) trong nhãn train mà không sửa bộ test; thêm ảnh có người đi bộ và xe tải; train vòng 3; và so với một nhóm chọn ngẫu nhiên cùng số ảnh.
