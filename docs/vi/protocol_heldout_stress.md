# Protocol q1380: phiên khoẻ giữ ra ngoài (q1380-heldout-stress-v1)

Trạng thái: viết trước khi chạy. Chưa có code và kết quả.

## Lý do

Với đầu vào đủ kênh và khi phiên huấn luyện cũng cấp cửa sổ hiệu chuẩn và test, nhiều detector đạt ROC-AUC rất cao (đầu vào phổ đạt khoảng 0,99 trên một phần QUGS A trong các lượt thăm dò đã xem trên cửa sổ test). Cấu hình đó ít còn chỗ để phân biệt các detector, và nó dùng chung một bản ghi khoẻ cho fit, hiệu chuẩn và test, điều mà các bài về rò rỉ dữ liệu cảnh báo. Protocol nâng độ khó theo lý do nguyên tắc, chốt tại đây và không chỉnh theo kết quả. Mất cảm biến không thuộc protocol này (tác giả quyết định: mất kênh ngẫu nhiên không làm giảm phát hiện một cách nhất quán).

## Thiết lập (mọi detector, cả hai dataset)

1. **Phiên khoẻ giữ ra ngoài (HellBridge).** Cửa sổ fit (50) và reference (10) chỉ lấy từ `MVS_P2_UDS_NM_Z_01`. Cửa sổ hiệu chuẩn là 40 cửa sổ đầu của `MVS_P2_UDS_NM_Z_02`; cửa sổ test khoẻ là 40 cửa sổ cuối của nó. Cửa sổ test hư hỏng giữ nguyên (DS1-DS8, mỗi trạng thái 80). Qatar chỉ có một bản ghi khoẻ nên không giữ phiên ra ngoài được; QUGS A giữ các khối thời gian của q1370 và nêu rõ giới hạn này.
2. **Chỉ đủ kênh.** Mọi kênh đều được đo; không bỏ hay che kênh nào.
3. **Họ đầu vào, khai báo một lần.**
   - Họ T: đầu vào miền thời gian theo recipe q1370.
   - Họ S: log-Welch từng kênh (cửa sổ Hann, 256 điểm, chồng 50%, mọi bin đến Nyquist, không chọn đỉnh), cùng quy tắc cho hai dataset.
   Mọi detector trong q1370 chạy ở họ T. Các baseline sâu và đối chứng không huấn luyện chạy thêm ở họ S. CLMM-Net chỉ chạy ở họ T; CLMM-Net đầu vào phổ không thuộc protocol này, và bảng ghi rõ là không có thay vì lặng lẽ so hai loại đầu vào khác nhau.
4. **View và đối chứng** như Bổ sung 1 của q1370: điểm gốc là chính, S2 và S3 là phụ, đối chứng năng lượng và ngẫu nhiên.
5. **Chỉ số.** ROC-AUC, pAUC 0,05, AU-PR kèm mức nền theo tỉ lệ lớp, balanced accuracy, recall, FPR tại ngưỡng khoẻ, recall tại FPR <= 5%, tỉ lệ báo động theo trạng thái; trung bình và SD mẫu qua mười seed. Không báo FPR 1% vì 40 cửa sổ hiệu chuẩn không phân giải được mức đó.
6. **Ngân sách.** Cùng giới hạn 50 epoch, dừng sớm patience 10, cùng batch và seed cho mọi detector. Không chọn siêu tham số bằng cửa sổ test.

## Giả thuyết, nêu trước khi chạy

- H1: chuyển hiệu chuẩn và test sang một bản ghi khoẻ giữ ra ngoài làm giảm recall tại ngưỡng khoẻ và tăng FPR cho phần lớn detector, và khoảng cách giữa các detector thay đổi.
- H2: các detector ở họ S giữ ROC-AUC cao hơn cùng detector ở họ T khi giữ phiên khoẻ ra ngoài.

Giả thuyết nào cũng có thể sai. Giả thuyết thất bại, hoặc baseline ngang hay hơn CLMM-Net, đều được báo cáo đúng như vậy và ghi vào NEGATIVE_RESULTS.md (EN và VI). Bài không bỏ một thiết lập sau khi thấy kết quả của nó.

## Bổ sung 1: kiểm soát nhiễu và báo trường hợp xấu nhất (viết trước mọi lượt chạy q1380)

Lý do: đầu vào thời gian thô xếp cửa sổ hư hỏng của QUGS A thấp hơn cửa sổ khoẻ vì điểm bám năng lượng đầu vào, còn đầu vào log-Welch đạt ROC-AUC gần 1,0 trên một phần QUGS A trong các lượt thăm dò dùng 10 trong 22 trạng thái và đã xem trên cửa sổ test. Mỗi trạng thái hư hỏng của QUGS A là một bản ghi riêng, nên detector phổ có thể nhận ra bản ghi chứ không phải hư hỏng. Vì vậy protocol cố định các kiểm soát dưới đây thay vì đặt mục tiêu mức kết quả. Kết quả được báo đúng như thu được.

1. **Phép thử nhận diện bản ghi (HellBridge).** Báo tỉ lệ cửa sổ khoẻ của bản ghi giữ ra ngoài (cửa sổ test UDS_02) bị báo động tại ngưỡng khoẻ, cho mọi detector và cả hai họ đầu vào. Họ nào báo động nhiều cửa sổ này được ghi là đang tách bản ghi, và ROC-AUC hư hỏng của nó được đọc kèm lưu ý đó.
2. **Không có đối chứng hay cách chấm phụ** (energy-only, random, Relative Energy, S2, S3 không thuộc protocol này, theo quyết định của tác giả). Chỉ dùng điểm gốc.
3. **Trường hợp xấu nhất, không chỉ trung bình.** Theo từng trạng thái hư hỏng (DS1-DS8; từng khớp của QUGS A) báo ROC-AUC so với cửa sổ khoẻ test, giá trị thấp nhất giữa các trạng thái, và recall tại FPR <= 5%.
4. **So sánh đầu vào ghép cặp.** Cùng detector, split, seed, ngân sách và quy tắc ngưỡng cho họ T và họ S; chỉ đổi đầu vào. Báo hiệu ghép cặp kèm SD mẫu qua mười seed.
5. **Giới hạn của QUGS A.** Chỉ một bản ghi khoẻ: không thể giữ phiên ra ngoài, nên kết quả QUGS A là trong cùng phiên và được ghi nhãn như vậy.
6. **Quy tắc đọc.** Nếu họ S vẫn gần 1,0 sau các kiểm soát này, bài nêu rằng bài toán dễ với đặc trưng phổ và định vị CLMM-Net ở các trạng thái khó nhất và độ ổn định ngưỡng. Không bỏ thiết lập nào sau khi thấy kết quả của nó.
