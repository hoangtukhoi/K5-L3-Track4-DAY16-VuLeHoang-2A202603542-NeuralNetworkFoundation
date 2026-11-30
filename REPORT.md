# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** 2A202603542   **Seed (in từ set_student):** 1979924054 (phiên `351b05ab`, `seed_offset = 0`)

## 0. Kết quả
Accuracy val của bản nộp **92.35%** (macro-F1 90.29%, train 100%) · Số lần chạy trong `runs.csv`: **30** (lượt nào cũng có dự đoán; sai số trung bình |dự đoán − thực tế| = 2.4 điểm).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
A: train 53.3%, val 46.4%, cả hai còn đang tăng và loss còn dốc xuống ở epoch 10, tức là **underfit**. Bằng chứng:
- **Loss bước 0 = 3.77 ≈ ln 43 = 3.76.** Nhãn, lớp đầu ra 43 chiều, cross-entropy và khởi tạo đều đúng. *Loại trừ:* lỗi nhãn, sai số lớp, khởi tạo hỏng.
- **Overfit 16 ảnh trong 200 bước.** Cấu hình A còn loss 1.72 (không học thuộc nổi). Cùng code đó khi bật chuẩn hoá đạt loss 0.016. *Loại trừ:* bug trong vòng huấn luyện (forward/backward/optimizer). Vấn đề nằm ở **thang đầu vào và tốc độ học**.
- **`feature_stats`.** HOG có mean mỗi cột 0.02–0.32, std 0.05–0.21. Màu có mean 0.27–0.39. Mọi đặc trưng đều dương, không tâm 0, thang lệch nhau, nên bề mặt loss méo và SGD lr 0.01 không momentum đi rất chậm (gradient không biến mất hay nổ: tỉ số lớp đầu/cuối là 0.84).
- **Trước/sau (B so với A):** chỉ bật `normalize=True` mà val tăng từ **46.4% lên 88.3%**. Thêm momentum 0.9 (C) lên **91.2%**.
- Ảnh A đoán sai: chủ yếu các biển cùng nhóm (biển tốc độ nhầm với nhau, No passing nhầm với No passing >3.5 t, các biển tam giác). Ảnh tối sai nhiều hơn một chút (58% so với 49%). 23/43 lớp đạt 0%.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---|---|---|---|
| A | Khởi điểm | – | 46.4* | 46.4 | underfit | đầu vào không chuẩn hoá, SGD thuần lr 0.01, ~1800 bước |
| B | A | normalize → True | 82 | 88.3 | ổn (gap 9) | đặc trưng tâm 0, std 1, tối ưu cân hơn |
| C | B | momentum 0 → 0.9 | 90 | 91.2 | ổn, train 100% | bước hiệu dụng ~lr/(1−β) lớn gấp 10 lần, tích luỹ hướng |
| D-lr1e-3 | C | lr → 0.001 | 82 | 88.4 | hơi underfit | bước nhỏ, gần mức B |
| D-lr0.1 | C | lr → 0.1 | 88 | 85.6 | overfit, dao động | bước quá lớn, nảy quanh đáy |
| D-lr0.5 | C | lr → 0.5 | 20 | 2.3 | **phân kỳ**, gradient nổ (~4·10¹⁸) | lr × momentum quá lớn, loss thành NaN |
| E | C | optimizer → adam (lr 0.01) | 82 | 86.4 | overfit (gap 13) | lr 0.01 quá lớn với Adam |
| E-lr | E | lr → 0.001 | 91 | 91.0 | ổn | lr hợp Adam, ngang C |
| F | C | batch 128 → 32 | 90 | 91.8 | ổn | gấp 4 số bước, gradient nhiễu hơn nên regularize nhẹ |
| F-lr | F | lr → 0.003 | 90.5 | 91.4 | ổn | bớt nhiễu nhưng học chậm hơn |
| G | C | hidden → (512,256) | 91 | 91.2 | ổn, train 100% | thêm sức chứa không giúp khi đã train 100% |
| H | G | epochs 10 → 30 | 91.5 | 91.4 | ổn/overfit nhẹ | đã học thuộc, thêm epoch không thêm thông tin |
| M | C | hidden → (256,)×6, relu | 88 | 81.3 | overfit (gap 16.5) | mạng sâu khó tối ưu hơn với cùng lr |
| M-sigmoid | M | activation → sigmoid | 6 | 4.7 | **gradient biến mất** (tỉ số 6.3·10⁻⁵) | σ' ≤ 0.25 nhân qua 6 lớp |
| M-tanh | M | activation → tanh | 88 | 86.8 | overfit | tanh'(0)=1 nên gradient vẫn qua được |
| S1-sigmoid | C | activation → sigmoid (1 lớp) | 85 | 90.9 | ổn | chỉ 1 lần nhân σ' |
| I | C | dropout → 0.3 | 91 | 91.9 | ổn | giảm học thuộc |
| J | C | weight_decay → 5e-4 | 90.5 | 91.3 | ổn | phạt L2 nhẹ |
| K | C | scheduler → cosine | 90.8 | 91.0 | ổn | gần như không đổi ở 10 epoch |
| L | C | input_noise → 0.1 | 90.5 | 91.1 | ổn | augmentation nhẹ |
| L-ls | C | label_smoothing → 0.1 | 90.5 | 90.9 | ổn | không giúp ở đây |
| X1 | I | hidden → (768,384) | 92.2 | 92.1 | ổn | mạng rộng + dropout |
| X2 | X1 | dropout 0.3 → 0.5 | 92.5 | 91.8 | hơi underfit trong 10 epoch | regularize mạnh hơn thì cần học lâu hơn |
| X3 | X2 | input_noise → 0.2 | 92.7 | 91.2 | hơi underfit trong 10 epoch | như trên |
| X4 | X3 | epochs 10 → 30 | 93.0 | 92.2 | ổn | có đủ bước để hội tụ khi regularize mạnh |
| X5 | X4 | scheduler → cosine | 93.2 | 92.2 | ổn | không đổi val, đường cong mượt hơn |
| X6 | X1 | batch 128 → 32 | 92.4 | 91.4 | overfit | với mạng rộng, batch nhỏ không giúp như ở F |
| X7 | X5 | weight_decay → 5e-4 | 92.4 | **92.35** | ổn (gap 7.6, nhỏ nhất) | thêm phạt L2 khi train 30 epoch |
| final | X7 | chạy lại, seed_offset 0 | 92.4 | 92.35 | ổn | huấn luyện tất định nên ra đúng X7 |

\*A được chạy hai lần. Lần đầu dự đoán 55%, lần chạy lại cùng seed dự đoán 46.4% (đã biết kết quả lần đầu).

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit: `compare(["A","B","C"])`.** Thấy loss của A vẫn dốc xuống, accuracy còn dưới 50%. Lý do: đầu vào không tâm 0 cộng với SGD thuần đi quá chậm. Sửa: chuẩn hoá (B 88.3%) rồi thêm momentum (C 91.2%).
2. **Phân kỳ: `compare(["C","D-lr0.1","D-lr0.5"])`.** Thấy C (lr 0.01) tăng đều, val loss ổn ở 0.30. Với lr 0.1, val acc nhảy răng cưa 83–87% và val loss tăng từ 0.95 lên 5.2. Với lr 0.5, loss thành NaN ngay trong epoch đầu, gradient cỡ 10¹⁸. Lý do: bước cập nhật vượt qua đáy rồi phóng đại dần. Sửa: giảm lr 10 lần.
3. **Gradient biến mất: `compare(["M","M-tanh","M-sigmoid"])` + `gradients(rM_sig)`.** Thấy sigmoid 6 lớp đứng yên ở 4.7%, đường gradient lớp đầu thấp hơn lớp cuối khoảng 4 bậc. Lý do: σ' ≤ 0.25 nhân qua 6 lớp. Sửa: ReLU, khởi tạo Xavier/He, BatchNorm, residual.

## 3. Cấu hình cuối
`hidden=(768,384)`, ReLU, SGD lr 0.01 momentum 0.9, `normalize=True`, dropout 0.5, input_noise 0.2, weight_decay 5e-4, batch 128, 30 epoch, cosine. Mạng có khoảng 1.70M tham số (< 2M).
- **Chuẩn hoá + momentum:** nền tảng, đưa val từ 46% lên 91% (A → C).
- **Mạng rộng (768,384):** thêm sức chứa (X1 +0.2 so với I).
- **Dropout 0.5 + input_noise 0.2 + weight decay:** ba lớp regularize, khoảng cách train−val giảm từ 8.8 (C) xuống 7.6 (X7). Riêng từng cái trong 10 epoch thì làm giảm val (X2, X3), vì mô hình cần nhiều bước hơn.
- **30 epoch + cosine:** cho mô hình đã regularize mạnh đủ thời gian hội tụ, lr giảm về 0 ở cuối để ổn định.

Ba lượt tốt nhất: X7/final 92.35%, X4 92.2%, X5 92.2%. Ba lượt tệ nhất: D-lr0.5 2.3% (phân kỳ), M-sigmoid 4.7% (gradient biến mất), A 46.4% (underfit).
Lớp yếu nhất là Roundabout mandatory (recall 0.10) và Go straight or left (recall 0.37, nhầm sang Ahead only). Lý do: ít ảnh train (210 và 120 ảnh) và hình dạng giống nhau. STOP có recall 1.00.

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** chạy C với 3 seed cho 91.03 / 91.14 / 91.21%, dao động khoảng 0.2 điểm. Nhiều khác biệt trong bảng (J, K, L, L-ls so với C; X4 so với X5 so với X7) nhỏ hơn hoặc ngang mức này, nên tôi **không chắc** chúng thật sự tốt hơn. Chỉ các thay đổi lớn (chuẩn hoá, momentum, sigmoid sâu, lr 0.5) là chắc chắn.
- **Giới hạn của val:** val 3870 ảnh nhưng chỉ có 129 biển thật (khối 30 ảnh). Lớp hiếm chỉ có 1 biển trong val, nên recall theo lớp rất nhiễu. Tôi chọn cấu hình cuối theo val sau gần 30 lượt, nên val có thể hơi lạc quan so với test.
- **Chưa thử:** AdamW với lr dò riêng, onecycle, dropout 0.4, mạng (1024,512) (vượt 2M tham số nên không thử được), Nesterov.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
1. X7 đổi optimizer sang AdamW lr 1e-3 (dò lr ở lượt riêng). Dự đoán 92.3–92.8%: Adam ở E-lr đã ngang SGD momentum.
2. X7 đổi epochs 30 → 50. Dự đoán khoảng 92.5%: regularize mạnh còn hưởng lợi từ thêm bước, nhưng mức tăng nằm trong nhiễu seed.
3. Chạy xổ số seed cho X7 để biết khoảng dao động thật của bản nộp. Dự đoán khoảng 92.0–92.6%.
