# Protocol q1380: phiên khoẻ giữ ra ngoài và stress mất cảm biến (q1380-heldout-stress-v1)

Trạng thái: viết trước khi chạy. Chưa có code và kết quả.

## Lý do

Với đầu vào đủ kênh và khi phiên huấn luyện cũng cấp cửa sổ hiệu chuẩn và test, nhiều detector đạt ROC-AUC rất cao (đầu vào phổ đạt khoảng 0,99 trên một phần QUGS A trong các lượt thăm dò đã xem trên cửa sổ test). Cấu hình đó ít còn chỗ để phân biệt các detector, và nó dùng chung một bản ghi khoẻ cho fit, hiệu chuẩn và test, điều mà các bài về rò rỉ dữ liệu cảnh báo. Câu hỏi của bài là phát hiện khi mất cảm biến, nên protocol nâng độ khó theo lý do nguyên tắc, chốt tại đây và không chỉnh theo kết quả.

## Thiết lập (mọi detector, cả hai dataset)

1. **Phiên khoẻ giữ ra ngoài (HellBridge).** Cửa sổ fit (50) và reference (10) chỉ lấy từ `MVS_P2_UDS_NM_Z_01`. Cửa sổ hiệu chuẩn là 40 cửa sổ đầu của `MVS_P2_UDS_NM_Z_02`; cửa sổ test khoẻ là 40 cửa sổ cuối của nó. Cửa sổ test hư hỏng giữ nguyên (DS1-DS8, mỗi trạng thái 80). Qatar chỉ có một bản ghi khoẻ nên không giữ phiên ra ngoài được; QUGS A giữ các khối thời gian của q1370 và nêu rõ giới hạn này.
2. **Mất cảm biến.** Đủ kênh và mất ngẫu nhiên 10%, 30%, 50% số kênh với mặt nạ 300-304 (như q1350 và q1370), ngưỡng tính lại dưới từng mặt nạ.
3. **Họ đầu vào, khai báo một lần.**
   - Họ T: đầu vào miền thời gian theo recipe q1370.
   - Họ S: log-Welch từng kênh (cửa sổ Hann, 256 điểm, chồng 50%, mọi bin đến Nyquist, không chọn đỉnh), cùng quy tắc cho hai dataset. Kênh mất được điền 0 sau chuẩn hoá, như họ T.
   Mọi detector trong q1370 chạy ở họ T. Các baseline sâu và đối chứng không huấn luyện chạy thêm ở họ S. CLMM-Net chỉ chạy ở họ T; CLMM-Net đầu vào phổ không thuộc protocol này, và bảng ghi rõ là không có thay vì lặng lẽ so hai loại đầu vào khác nhau.
4. **View và đối chứng** như Bổ sung 1 của q1370: điểm gốc là chính, S2 và S3 là phụ, đối chứng năng lượng và ngẫu nhiên.
5. **Chỉ số.** ROC-AUC, pAUC 0,05, AU-PR kèm mức nền theo tỉ lệ lớp, balanced accuracy, recall, FPR tại ngưỡng khoẻ, recall tại FPR <= 5%, tỉ lệ báo động theo trạng thái; trung bình và SD mẫu qua mười seed. Không báo FPR 1% vì 40 cửa sổ hiệu chuẩn không phân giải được mức đó.
6. **Ngân sách.** Cùng giới hạn 50 epoch, dừng sớm patience 10, cùng batch và seed cho mọi detector. Không chọn siêu tham số bằng cửa sổ test.

## Giả thuyết, nêu trước khi chạy

- H1: chuyển hiệu chuẩn và test sang một bản ghi khoẻ giữ ra ngoài làm giảm recall tại ngưỡng khoẻ và tăng FPR cho phần lớn detector, và khoảng cách giữa các detector thay đổi.
- H2: các detector dựa trên phổ gộp qua các kênh mất nhiều hơn khi mất 50% kênh so với khi đủ kênh.
- H3: CLMM-Net ở họ T mất ít hơn TimesNet-1024 khi mất kênh.

Giả thuyết nào cũng có thể sai. Giả thuyết thất bại, hoặc baseline ngang hay hơn CLMM-Net, đều được báo cáo đúng như vậy và ghi vào NEGATIVE_RESULTS.md (EN và VI). Bài không bỏ một thiết lập sau khi thấy kết quả của nó.
