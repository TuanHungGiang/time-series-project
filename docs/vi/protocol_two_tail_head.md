# Protocol q1400: một đầu chấm điểm chỉ dùng dữ liệu khoẻ cho CLMM-Net trên Z24 và HellBridge (q1400-two-tail-head-v1)

Trạng thái: viết trước mọi lượt chạy q1400. Code được commit cùng protocol. Lượt chạy đầu là một seed (20270905) trên cả hai cầu.

## Lý do

Lượt chạy batch 60 ngày 2026-12-10 (seed 20270905, 50 epoch, patience 10) cho thấy ba vấn đề của điểm `clmm_paper` hiện tại:

1. Z24: khi đủ kênh, bộ điều hợp không hoạt động nên `clmm_paper` bằng TimesNet (AUROC 0,696). Năng lượng không cần huấn luyện của tensor điền 0 đạt 0,860, và hàng LSTM-AE được tái lập bằng bộ tái tạo luôn trả về 0 (0,8825 so với 0,8823 ở 50% mất kênh).
2. HellBridge: cùng năng lượng đó chỉ đạt 0,52-0,54, còn `clmm_paper` đạt 0,78-0,86. Không có đầu nào của lượt chạy đó dùng được cho cả hai cầu.
3. Hướng điểm Z24 trong các runner hiện tại được chọn bằng bản ghi validation có nhãn (bản ghi hư hỏng nằm trong tập validation), điều mà phương pháp chỉ dùng dữ liệu khoẻ không được làm.

Protocol này chốt một đầu, một quy tắc hướng và một quy tắc chọn chỉ dùng dữ liệu khoẻ, và nêu cách đánh giá trước khi chạy.

## Công bố điều đã thấy

Chỉ số test của seed 20270905 cho `clmm_paper`, `timesnet_native` và các điểm năng lượng trên cả hai cầu đã được thấy trước khi viết protocol. Vì vậy họ ứng viên dưới đây được chọn sau khi thấy lượt đó. Trọng số không được chọn trên cửa sổ test nào (quy tắc bên dưới), nhưng lượt thử này không phải xác nhận sạch. Xác nhận dùng mười seed chưa từng chạy với các đầu này (20270906 đến 20270915) và báo riêng.

## Dữ liệu và huấn luyện (không đổi)

Giống lượt 2026-12-10: cách chia EADP của Z24 (18 nhóm thu thập, chiến dịch khoẻ 01 cho fit, tham chiếu, hiệu chuẩn; test như trong `eadp_split.py`), HellBridge P2_NM_Z (cửa sổ 1.024 mẫu), mặt nạ mất kênh ngẫu nhiên 10/30/50% và đủ kênh, backbone TimesNet 2 TimesBlock và d_model 64, bộ điều hợp 32 đơn vị ẩn, batch 60, tối đa 50 epoch cho backbone và cho bộ điều hợp, patience 10, khôi phục epoch tốt nhất, ngưỡng cảnh báo như cũ (Z24 Q90 của điểm hiệu chuẩn khoẻ cùng mặt nạ, HellBridge FPR danh nghĩa 5%). Huấn luyện không đổi.

## Đầu chấm điểm (chốt từ trước)

Với một cửa sổ dưới một mặt nạ, Z_w là điểm phần dư làm trắng `clmm_paper` như trong bản thảo (chỉ đuôi trên, không đảo dấu) và Z_E là năng lượng các kênh quan sát (có trọng số ổn định, chuẩn hoá bằng trung vị và MAD của tham chiếu khoẻ, như `run_clmm_weighted_energy_shared.py`):

S_w = Z_w + w · |Z_E|,  w thuộc {0; 0,5; 1; 2; 4}.

- Hướng: cả hai số hạng là đuôi trên cố định; |Z_E| hai phía, vì không biết dấu thay đổi năng lượng khi hư hỏng nếu không có nhãn hư hỏng. Không dùng nhãn hay bản ghi hư hỏng nào để định hướng điểm trong protocol này. Hướng chọn bằng nhãn validation của các runner cũ chỉ báo như cột chẩn đoán (`energy_weighted_oneside_diag`).
- `clmm_paper` trên Z24 là biến thể đuôi trên, nên có thể khác `clmm_paper` của lượt 2026-12-10 vốn dùng đuôi dưới chọn theo nhãn ở một số nhóm.
- Đối chứng báo với cùng mặt nạ: `timesnet_native` (quy ước baseline của bộ đánh giá hiện tại, chọn hướng theo nhãn trên Z24, giữ nguyên và đánh dấu), `energy_zero_filled_two_tail` (đối chứng dự đoán 0, trọng số đều), `energy_weighted_two_tail` (w = vô cùng) và mọi S_w.

## Chọn w (chỉ dùng dữ liệu khoẻ, chốt trước khi chạy)

Với mỗi cầu, tính độ lệch giữa các phiên khoẻ của từng ứng viên chỉ trên cửa sổ validation khoẻ (split = val và label = 0; hàm kiểm tra khẳng định không dùng hàng nào khác):

shift(w) = max trên các điều kiện mất kênh của trung bình theo replicate của (max_s med_s − min_s med_s) / max(median_s MAD_s, 0,05 · SD gộp),

với s là phiên khoẻ: các nhóm thu thập có bản ghi validation khoẻ (Z24), hoặc các bản ghi trong tập validation khoẻ (HellBridge). Nếu chỉ có một phiên, chia các cửa sổ hiệu chuẩn đã sắp thứ tự thành hai nửa liên tiếp. Chọn w có shift(w) nhỏ nhất; hoà trong 0,01 thì lấy w nhỏ hơn. w được chọn ghi vào `selection.json` trước khi tính chỉ số test. Shift thấp nghĩa là điểm ít phụ thuộc vào phiên khoẻ nào được dùng. Tiêu chí này không đo được năng lực phát hiện; nó chỉ loại các đầu coi danh tính phiên là tín hiệu, đúng lỗi tìm thấy trong chẩn đoán q1390.

## Phán quyết lượt thử (seed 20270905), chốt trước khi chạy

Ở 30% và 50% mất kênh trên mỗi cầu, đầu được chọn chỉ được chuyển sang xác nhận mười seed nếu thoả tất cả:
1. AUROC của đầu được chọn không thấp hơn `timesnet_native` và `clmm_paper` đuôi trên.
2. Recall tại giới hạn FPR thấp (Z24 FPR 0; HellBridge FPR tối đa 5%) không thấp hơn `timesnet_native` quá 0,05.
3. AUROC của đầu được chọn nằm trong 0,02 hoặc cao hơn đối chứng tốt nhất giữa `energy_zero_filled_two_tail` và `energy_weighted_two_tail`.

Nếu điều kiện 3 không đạt, bản thảo không nói đầu này tốt nhất trên cầu đó; nếu điều kiện 1 hoặc 2 không đạt ở một cầu nào, kết quả vào `NEGATIVE_RESULTS.md` (tiếng Anh và tiếng Việt) và không chọn thêm gì trên seed này. Số test của lượt thử không bao giờ được dùng để đổi họ ứng viên, lưới w hay các quy tắc trên.

## Báo cáo

Báo mọi cột và mọi giá trị w; một seed không có khoảng tin cậy và được gọi là lượt thử. Recall của Z24 báo tại ngưỡng cảnh báo (`recall`), còn recall tại FPR 0 (`recall_low_fpr`) ghi nhãn chẩn đoán, không trộn lẫn.

## Ngoài phạm vi

Local Scan không nằm trong lượt thử này (lượt thử chỉ tách riêng đầu chấm điểm). Các điều kiện mất cảm biến ngoài 10/30/50% ngẫu nhiên không chạy.
