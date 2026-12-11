# Protocol q1410: đánh giá Z24 với hướng điểm cố định và dịch chuyển trạng thái khoẻ được tách riêng (q1410-z24-fixed-direction-v1)

Trạng thái: viết trước mọi lượt chấm điểm q1410. Giai đoạn A cần các file điểm đã lưu của các lượt trước; giai đoạn B cần code chưa viết. Không có kết quả nào được tuyên bố ở đây.

## Lý do

Phép thăm dò không huấn luyện trên giao thức Z24 18 nhóm (`scripts/z24_energy_direction_probe.py`, 2026-12-11) cho thấy:
- Cả 12 bản ghi khoẻ validation và test có năng lượng cửa sổ cao hơn xa phân bố fit khoẻ của nhóm (z chuẩn hoá từ 1,4 đến 171; trung vị 8,05 ở validation và 16,8 ở test), trong khi 252 bản ghi hư hỏng nằm gần phân bố fit (trung vị z lần lượt 0,70 và 0,24).
- Năng lượng với đuôi trên cố định cho AUROC test 0,144; dấu chọn theo nhãn cho 0,856. Các runner cũ chọn dấu điểm của mọi mô hình bằng bản ghi validation có nhãn, và đối chứng tái tạo bằng 0 của LSTM-AE cùng đối chứng năng lượng chỉ đạt khoảng 0,86 nhờ dấu đó.
- Các bản ghi khoẻ dùng để đánh giá là trạng thái khoẻ khác (01 hoặc 08) so với bản ghi huấn luyện của cùng nhóm cảm biến, nên dịch chuyển trạng thái khoẻ, không phải hư hỏng, tách chúng khỏi dữ liệu fit. Chỉ có 6 bản ghi khoẻ test.

Do đó xếp hạng detector trên giao thức này trộn ba thứ: phát hiện hư hỏng, dấu chọn theo nhãn và dịch chuyển trạng thái. Protocol này tách ba thứ đó ra trước khi đưa ra bất kỳ nhận định nào về CLMM-Net, TranAD hay các baseline khác.

## Giai đoạn A: đọc lại điểm đã lưu (không huấn luyện lại)

Đầu vào: `scores.csv.gz` và file dấu của các lượt Z24 trước (lượt batch 60 ngày 2026-12-10 và lượt baseline đứng sau bảng chuẩn). Với mỗi mô hình và mỗi điều kiện mặt nạ:
1. AUROC hướng cố định: điểm thô với đuôi trên theo tài liệu (điểm lớn hơn nghĩa là bất thường hơn), không có dấu chọn theo nhãn. Đây là số chính.
2. AUROC kiểu cũ: với dấu chọn theo nhãn, báo như chẩn đoán và đánh dấu.
3. Đồng nhất hướng: dấu theo nhãn có bằng +1 hay không. Mô hình có dấu nhãn bằng -1 được báo là đảo, và AUROC kiểu cũ của nó không dùng để xếp hạng.
4. Dịch chuyển trạng thái khoẻ: AUROC giữa các bản ghi khoẻ test và cửa sổ tham chiếu fit của cùng nhóm (0,5 nghĩa là không dịch chuyển), theo từng mô hình.
5. Hư hỏng so với các bản ghi khoẻ test, theo từng trạng thái hư hỏng (03, 07, 09, 11, 12, 13, 15), kèm số bản ghi.

Quy tắc đọc, chốt tại đây: AUROC kiểu cũ trên 0,5 mà AUROC hướng cố định dưới 0,5 được đọc là "phát hiện dịch chuyển trạng thái khoẻ, không phải hư hỏng"; nhận định xếp hạng chỉ dùng AUROC hướng cố định; không chọn hướng, trạng thái hay nhóm nào trên bản ghi test.

## Giai đoạn B: cách chia không có dịch chuyển trạng thái (huấn luyện và chấm điểm mới)

Với mỗi nhóm thu thập, 63 cửa sổ 1.024 mẫu của mỗi bản ghi huấn luyện khoẻ (65.530 mẫu) được dùng theo khối thời gian: cửa sổ 1-36 fit, 38-45 tham chiếu, 47-52 hiệu chuẩn, 54-63 test trong cùng trạng thái (cửa sổ 37, 46 và 53 bỏ làm khoảng đệm). Fit và tham chiếu được lấy đều xuống 8 cửa sổ mỗi tập, như trong runner chung (`Z24_WINDOWS = 8`). Bản ghi hư hỏng và bản ghi khoẻ khác trạng thái giữ nguyên. Bản ghi được chấm bằng trung vị theo cửa sổ như trước. Hiệu chỉnh sau lần chạy Kaggle đầu tiên (dừng trước khi ra điểm nào): bản ghi huấn luyện trạng thái 08 của setup 4-9 có 64 cửa sổ (12 bản ghi còn lại có 63), nên chỉ dùng cửa sổ 1-63 của mỗi bản ghi và bỏ cửa sổ thứ 64; không có điểm hay nhãn nào dẫn tới quy tắc này.

Các tập đánh giá:
- H_within: các cửa sổ test cùng trạng thái (không dịch chuyển trạng thái; lạc quan vì cùng phiên, và nói rõ như vậy).
- H_cross: 6 bản ghi khoẻ test của trạng thái khác (có dịch chuyển trạng thái).
- Hư hỏng: 126 bản ghi hư hỏng test.

Chỉ số chính: AUROC hướng cố định của hư hỏng so với H_within. Chỉ số phụ: so với H_cross, và ngưỡng cảnh báo từ cửa sổ hiệu chuẩn (Q90, mức bản ghi) với recall và tỉ lệ báo động giả trên H_within và H_cross riêng. Khoảng cách giữa hai AUROC được báo là chi phí dịch chuyển trạng thái của từng mô hình.

Mô hình: CLMM-Net (`clmm_paper` đuôi trên và, nếu q1400 chấp nhận, đầu được chọn), TimesNet, TranAD, ModernTCN, LSTM-AE, CNN-AE 1D, ScatterAD, PCA-SPE và đối chứng năng lượng dự đoán 0, với batch 60 chung, tối đa 50 epoch, patience 10, và seed 20270906-20270915 (mười seed; PCA-SPE và đối chứng năng lượng một lần). Không chỉnh gì trên tập đánh giá nào.

## Điều được coi là phát hiện

- Chỉ nói mô hình này hơn mô hình kia trên Z24 nếu hiệu AUROC hướng cố định ghép theo seed trên H_within dương ở ít nhất 8 trên 10 seed và hiệu trung bình vượt 0,02; cùng phép đó trên H_cross được báo riêng.
- Nếu AUROC của một detector so với H_cross xuống dưới 0,5 trong khi so với H_within vượt 0,5, nó được báo là nhạy với dịch chuyển trạng thái; đây là kết quả về phương pháp, không phải lượt chạy hỏng.
- Nếu bảng baseline chuẩn thay đổi đáng kể khi dùng hướng cố định (AUROC nào đổi hơn 0,05), bản thảo dùng số hướng cố định và đưa số kiểu cũ vào chú thích.

## Ngoài phạm vi

Không đổi kiến trúc CLMM-Net. Điều kiện mất cảm biến không chạy ở giai đoạn B. Chuyển phổ R2 của q1390 và đầu q1400 chỉ được đánh giá bằng protocol này sau khi các lượt chạy của chúng xong.
