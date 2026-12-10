# Protocol q1390: vì sao đầu vào phổ đạt cao trên Z24, và một thay đổi chốt trước để chuyển sang CLMM-Net (q1390-z24-diagnosis-v1)

Trạng thái: viết trước mọi lượt chạy q1390. Chưa có code và kết quả. Chỉ đủ kênh, không mất cảm biến. Chỉ Z24.

## Lý do

Trên Z24 theo cách chia dữ liệu của EADP, baseline đầu vào thời gian đạt AUROC 0,67-0,75 và balanced accuracy 0,49-0,54, còn đầu vào phổ cao rõ rệt (ghi chép dự án: PCA phổ 0,90 theo protocol v3.1). Nguyên nhân chưa rõ: có thể là tín hiệu hư hỏng thật, hoặc là việc tách các setup khoẻ. Protocol này trước hết chẩn đoán nguyên nhân trên phần phát triển của dữ liệu, rồi kiểm tra một thay đổi có tên trên phần xác nhận tách riêng. Không chỉnh gì trên phần xác nhận.

## Dữ liệu (cách chia của bản preprint EADP, dùng như một cách chia dữ liệu và có trích dẫn)

Năm kênh tham chiếu R1V, R2V, R2L, R2T, R3V ở 100 Hz, chỉ bản ghi môi trường (AVT). Một cửa sổ là 1.024 mẫu (khoảng 10,2 s); dùng 60 cửa sổ không chồng đầu tiên của mỗi bản ghi. Chiến dịch khoẻ 01 theo setup: setup 1-4 fit, setup 5 checkpoint, setup 6-7 hiệu chuẩn ngưỡng, setup 8-9 test khoẻ. Cửa sổ hư hỏng từ chiến dịch 03-07 và 09-17 (mọi setup); chiến dịch 08 báo riêng và không tính vào chỉ số nhị phân (chiến dịch 02 không nằm trong cách chia của `eadp_split.py`). Ngưỡng: phân vị 95 (nội suy `higher`) của điểm hiệu chuẩn. Phần này đã đối chiếu với `eadp_split.py` (Bổ sung 1 bên dưới).

**Phần phát triển và phần xác nhận, chốt tại đây.**
- Phát triển: chiến dịch hư hỏng 03, 05, 07, 09, 11, 13, 15, 17 và setup test khoẻ 8.
- Xác nhận: chiến dịch hư hỏng 04, 06, 10, 12, 14, 16 và setup test khoẻ 9. Không chấm điểm cho tới khi quy tắc chuyển giao dưới đây đã được commit.
- Cửa sổ fit, checkpoint và hiệu chuẩn dùng chung cho cả hai phần.

## Biểu diễn (cùng detector, split, seed, ngân sách và quy tắc ngưỡng ở mọi bậc)

- R0: đầu vào miền thời gian như `baselines_eadp.py`.
- R1: log-Welch chưa trừ trung bình, kèm VMD trong từng bản ghi (2 mode, alpha 150) và trọng số modal ("Without EADP" của preprint).
- R2: R1 với log-phổ từng kênh đã trừ trung bình theo tần số.
- R3: R2 cộng tỉ lệ công suất của năm dải tham chiếu (chính EADP). R3 chỉ là tham chiếu chẩn đoán, không nhận là đóng góp của bài này.
Tham số phổ theo Bảng 1 của preprint (K = 120 bin trên 2-35 Hz, năm đỉnh PSD khoẻ cộng trừ 0,3 Hz, độ dài chuỗi H = 16) và không đổi.

## Chẩn đoán (chỉ trên phần phát triển; D1-D5 báo trung bình và SD mẫu qua mười seed)

- D1: AUROC, pAUC tại FPR 0,05, balanced accuracy, recall, FPR cho từng bậc và từng detector của `baselines_eadp.py` (PCA-SPE, LSTM-AE, TranAD, TimesNet, ModernTCN, ScatterAD, CNN-AE), ghép cặp giữa các bậc.
- D2: AUROC theo từng chiến dịch hư hỏng, và giá trị nhỏ nhất.
- D3: phép thử tách setup khoẻ: AUROC của setup test khoẻ 8 so với cửa sổ hiệu chuẩn (setup 6-7), cho từng bậc. Bậc nào tách được các setup khoẻ thì được đọc kèm lưu ý đó.
- D4: tương quan Spearman của điểm với log năng lượng cửa sổ.
- D5: đóng góp theo từng kênh và từng dải tần (độ thay đổi AUROC khi bỏ một kênh, bỏ một dải).

## Chuyển sang CLMM-Net (một thay đổi, đặt tên trước khi chấm phần xác nhận)

Sau D1-D5, tác giả đặt tên một thay đổi cho pipeline CLMM-Net miền thời gian xuất phát từ chẩn đoán (một bước tiền xử lý hoặc một kênh đầu vào mang thứ mà bậc tốt nhất mang). Thay đổi này được commit làm Bổ sung 2 của protocol, kèm định nghĩa chính xác, trước khi chấm phần xác nhận.

Quy tắc chấp nhận, chốt tại đây: trên phần xác nhận, qua mười seed ghép cặp, CLMM-Net đã thay đổi phải hơn CLMM-Net gốc ít nhất 0,03 AUROC trung bình và 0,03 balanced accuracy trung bình, với AUROC cao hơn ở ít nhất 8 trên 10 seed. Nếu không thì không chấp nhận và kết quả được ghi vào NEGATIVE_RESULTS.md (EN và VI).

## Báo cáo

Báo tất cả các bậc, detector và phần dữ liệu, kể cả những kết quả không ủng hộ việc chuyển giao. Không bỏ cấu hình nào sau khi thấy kết quả. Z24 chỉ có năm kênh nên các kết luận về quan hệ không gian giữa nhiều cảm biến nằm ngoài phạm vi.

## Bổ sung 1 (trước khi chạy): đối chiếu cách chia với `eadp_split.py`, và cách cài đặt

- Văn bản trước ghi "cửa sổ 60 giây" và số lượng 120/30/60/60. Code dùng cửa sổ 1.024 mẫu (khoảng 10,2 s), 60 cửa sổ mỗi bản ghi, chia theo setup; số lượng suy ra từ số bản ghi. Vai trò các phần (setup 1-4 fit, 5 checkpoint, 6-7 hiệu chuẩn, 8-9 test) khớp với code. Phần phát triển dùng setup khoẻ 8, phần xác nhận dùng setup 9.
- Đầu vào phổ: Welch 256 mẫu mỗi đoạn, chồng 50%, dải 2-35 Hz; năm dải tham chiếu là năm đỉnh nổi bật nhất của phổ log trung bình của dữ liệu khoẻ, mỗi dải nửa rộng 0,3 Hz. Các giá trị này được cố định tại đây.
- VMD cài trong `z24_diagnosis.py` (hai mode, alpha 150, mode đầu ở tần số 0, không có dual ascent), áp dụng dọc các cửa sổ của từng bản ghi. Mức R3 theo cách chèn tỉ lệ công suất của preprint; nó là tham chiếu chẩn đoán, không phải baseline.
- Bộ phát hiện cho D1 là bảy baseline của `baselines_eadp.py` với ngân sách ở đó (50 epoch, patience 10, batch 32), 10 seed, PCA-SPE chạy một lần. Bộ phát hiện không nhận được dạng đầu vào của một mức thì được báo là lỗi, không bị bỏ.
- Chưa kiểm chứng: cài đặt có tái tạo được số của preprint hay không. Lần chạy đầu chỉ báo D1-D5 trên phần phát triển; `--confirm` tắt theo mặc định.

## Bổ sung 2 (trước khi chấm phần xác nhận): thay đổi đã đặt tên cho CLMM-Net

Tác giả chọn sau khi đọc D1-D5 trên phần phát triển (một seed, nên căn cứ còn yếu; lý do ghi bên dưới, không phải kết quả).

- **Thay đổi.** CLMM-Net nhận biểu diễn R2 thay cho đầu vào miền thời gian của `baselines_eadp.preprocess`. R2 đúng như `z24_diagnosis.represent("R2", ...)`: Welch (256 mẫu mỗi đoạn, chồng 50%, dải 2-35 Hz), log10, phổ log của từng kênh được căn giữa theo tần số, mode VMD tần thấp dọc các cửa sổ của mỗi bản ghi (hai mode, alpha 150), rồi z-score theo từng toạ độ với trung bình và độ lệch chuẩn chỉ từ cửa sổ fit. Độ dài chuỗi của backbone đặt bằng số bin; không đổi kiến trúc, hàm mất mát, bộ tối ưu, ngân sách (50 epoch, patience 10, batch 60), thiết lập Local Scan hay quy tắc ngưỡng. Nếu CLMM-Net không chạy được với đúng một thay đổi này thì ghi là lỗi và không áp dụng.
- **So sánh.** CLMM-Net đã đổi (đầu vào R2) với CLMM-Net gốc (đầu vào thời gian, R0), cùng cửa sổ fit, checkpoint và hiệu chuẩn, cùng danh sách seed (mười seed của `z24_diagnosis.SEEDS`), đủ kênh, chấm trên phần xác nhận (chiến dịch 04, 06, 10, 12, 14, 16 và setup khoẻ 9). Quy tắc chấp nhận của protocol giữ nguyên.
- **Lý do từ D1-D5 (phần phát triển, 1 seed).** TimesNet trên R2 đạt AUROC 0,918 trong khi tách setup khoẻ 8 khỏi các setup hiệu chuẩn chỉ 0,39, trường hợp sạch nhất. Với PCA-SPE và ModernTCN, độ tách khoẻ-khoẻ là 0,64-0,68 ở R1-R2, nên một phần mức tăng có thể là tách setup. R3 không vượt R2. Không có dải tham chiếu hay kênh đơn nào mang tín hiệu (D5), trừ một kênh (chỉ số 3) mà bỏ đi làm AUROC của PCA-SPE giảm 0,10.
- **Giới hạn nêu trước.** BA của TimesNet trên R2 là 0,605 (recall 0,26 ở ngưỡng hiệu chuẩn) so với AUROC 0,918, nên điều kiện BA tăng 0,03 có thể không đạt dù AUROC tăng; kết quả đó sẽ được báo nguyên như vậy. TranAD và ScatterAD dưới mức ngẫu nhiên trên đầu vào phổ nên không dùng làm tham chiếu. Phần xác nhận chưa được chấm.
- **Thứ tự.** Commit code của thay đổi trước; sau đó mới dùng `--confirm` (và chỉ cho so sánh CLMM-Net).


## Bổ sung 3 (trước khi chấm phần xác nhận): tắt khối khuếch đại phổ ở cả hai nhánh

Bổ sung 2 không chạy được như đã viết: khối khuếch đại phổ của CLMM-Net (`hellbridge_spectral_kaggle.py`) tính phổ Welch với đoạn 512 mẫu của chuỗi thời gian, mà đầu vào R2 chỉ khoảng 85 bin nên không có chuỗi đó (và phổ của một phổ không có nghĩa vật lý). Quyết định của tác giả: tắt thống kê đó ở **cả hai** nhánh (R0 và R2) rồi so sánh.

- Cài đặt: `z24_transfer.disable_spectral_gain()` thay thống kê bằng số 0. Với đủ kênh, không điểm nào được báo cáo dùng nó (các cột `spectral`, `observed_spectrum`, `clmm_spectral` có dùng và không được báo cáo). Kiểm tra tổng hợp ở 1.024 mẫu xác nhận điểm native, paper và Local Scan không đổi khi thay.
- Hệ quả cần nêu trong bài: với đủ kênh, bộ điều hợp không hoạt động nên tái dựng giống nhau có hay không có nó, và điểm paper bằng điểm TimesNet native (đã kiểm tra trong smoke test). Vì vậy CLMM-Net với đủ kênh chỉ khác backbone TimesNet ở khối Local Scan. So sánh của Bổ sung 2 thực chất là so TimesNet cộng Local Scan trên R2 với cùng thứ đó trên R0.
- Điểm báo cáo mỗi nhánh: TimesNet native, paper và Local Scan (CLMM-Net, điểm của quy tắc chấp nhận). Mọi thứ khác của Bổ sung 2 giữ nguyên, gồm quy tắc chấp nhận, mười seed ghép cặp và phần xác nhận (chấm bằng `--confirm` sau commit này).
- Không khẳng định: kết quả này chuyển sang trường hợp mất cảm biến hay sang CLMM-Net đầy đủ với khối khuếch đại.
