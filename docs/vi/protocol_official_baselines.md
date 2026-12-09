# Protocol q1370: chạy baseline theo đúng code gốc

Code: `src/clmm_timesnet/official_baselines.py` và `src/clmm_timesnet/official_benchmark.py`.
Launcher: `experiments/kaggle_official_baselines_1seed.py` (1 seed, batch train 60).

## Lý do

Runner q1350 train mọi mạng trên nguyên cửa sổ 1.024 mẫu với batch 48. Vì QUGS A chỉ có 32 cửa sổ fit và HellBridge có 50, mỗi epoch chỉ có 1–2 bước tối ưu. Ngoài ra:

- TranAD và ScatterAD lệch khỏi code gốc.
- Các baseline tái tạo tính cả lỗi ở những kênh đã điền 0.
- TimesNet chọn chu kỳ dựa trên cả batch, trong khi batch trộn nhiều cửa sổ test.

## Mỗi baseline giờ theo cấu hình nào

| Model | Độ dài đầu vào | Optimizer, lr, lịch giảm lr | Epoch, chọn checkpoint | Nguồn gốc |
|---|---|---|---|---|
| TimesNet | 100 | Adam 1e-4, type1 | 3, val tốt nhất, patience 3 | TSLib PSM (d_model 64, d_ff 64, e_layers 2, top_k 3, num_kernels 6) |
| ModernTCN | 100 | Adam 3e-4, type1 | 2, val tốt nhất, patience 10 | `scripts/SWaT.sh` (dims 128, dw_dims 256, RevIN không affine) |
| TranAD | cửa sổ 10 | AdamW 1e-4, StepLR(5, 0.9) | 5, epoch cuối | `models.py` + `main.py`; loss 2 pha có trọng số theo epoch, không shuffle |
| ScatterAD | 110, cạnh bán kính 1 | Adam 1e-4 | 10, epoch cuối | `MSL.sh` + `solver.py`; hidden 512, điểm = 1/min dist + temporal |
| CNN-AE 1D | 288 | Adam 1e-3 | ≤ 50, early stop patience 5 | Ví dụ Keras; train bằng MSE, chấm điểm bằng MAE |
| AR(5)-MSD | cả cửa sổ | AR(5) + Mahalanobis | 20 bản sao nhiễu, SNR 20 | Svendsen et al. (2022) |

## Quy tắc chung cho mọi model

- **Ngân sách epoch chung** (mặc định của launcher): mọi model học sâu chạy tối đa 50 epoch, dừng nếu 10 epoch liền loss validation trên dữ liệu healthy không giảm, và lấy lại epoch tốt nhất. Quy tắc này thay cho số epoch và cách chọn epoch cuối của code gốc trong bảng. Loss validation của TranAD chỉ tính lỗi pha 2 (chính là điểm dùng để chấm), để các epoch được so trên cùng một mục tiêu. Đặt `--max-epochs 0` để quay về số epoch gốc.
- Batch train giống nhau cho mọi model (launcher đặt 60; script gốc dùng 128).
- Train trên mọi cửa sổ con stride 1 của các cửa sổ healthy dùng để fit. Tập reference đóng vai trò tập validation của code gốc.
- Chấm điểm mỗi cửa sổ 1.024 mẫu bằng cách chia thành các cửa sổ con không chồng nhau; cửa sổ con cuối được căn theo cuối cửa sổ.
- Kênh mất được điền 0 sau khi z-score. Damage index chỉ tính trên các kênh còn đo.
- Mỗi cửa sổ được chấm riêng. TimesNet-1024 và CLMM-Net chấm với batch 1.

## Chỗ lệch so với code gốc

- **ScatterAD:** biến `center` trong code gốc là vector 1 chiều nhưng lại gọi `norm(dim=1)`, nên chạy là lỗi. Ở đây `center` được tạo với shape `[1, hidden]`, đúng shape mà phần còn lại của code gốc đang giả định.
- **TranAD:** chạy bằng float32. lr lấy theo giá trị của SMD (1e-4).
- **Ngưỡng:** không dùng các ngưỡng lấy từ tập test (anomaly ratio, POT) và không dùng point adjustment. Mọi method dùng chung ngưỡng hiệu chỉnh trên dữ liệu healthy.
- **AR(5)-MSD:** train trên fit + reference; không dùng ngưỡng Monte Carlo của paper.

## CLMM-Net

Giữ nguyên CLMM-Net; launcher cho CLMM cùng giới hạn 50 epoch, patience 10. Vì batch 60 lớn hơn số cửa sổ fit, backbone chỉ có 1 bước tối ưu mỗi epoch trên cả hai bộ dữ liệu. Cần ghi rõ điều này khi báo cáo kết quả.

## Trạng thái

Code mới qua kiểm tra cú pháp, chưa train hay chấm điểm lần nào. Kết quả còn chờ.

## Bổ sung 1: cách chấm điểm công bằng và đối chứng (viết trước khi chạy q1370)

Lý do: ở q1350, điểm gốc của ModernTCN, TranAD, PCA-SPE, CNN-AE và ScatterAD xếp cửa sổ hư hỏng thấp hơn cửa sổ khoẻ trên QUGS A (ROC-AUC 0,17 đến 0,34). Điểm của chúng đi theo năng lượng đầu vào của cửa sổ (Spearman với năng lượng 0,92 đến 1,00 với ModernTCN, TranAD và PCA-SPE), và trên split này mọi trạng thái hư hỏng đều có trung vị năng lượng thấp hơn cửa sổ khoẻ. QUGS A chỉ có một bản ghi khoẻ nên không thể quy chênh lệch năng lượng hoàn toàn cho hư hỏng.

Quy tắc, chốt trước khi đọc bất kỳ kết quả q1370 nào:

1. **Cách chấm chính.** Điểm gốc của từng detector, báo động khi vượt ngưỡng hiệu chuẩn từ dữ liệu khoẻ. Giữ nguyên và là bảng trong bài chính. Không chọn chiều điểm bằng nhãn hư hỏng.
2. **Cách chấm phụ, tính cho mọi detector theo cùng một quy tắc, báo cáo cạnh nhau.**
   - S2, điểm hiệu chỉnh theo năng lượng: s* = s - (a + b log E), E là bình phương trung bình của đầu vào cửa sổ, a và b fit bình phương tối thiểu chỉ trên cửa sổ hiệu chuẩn khoẻ. Chiều vẫn là "điểm cao là bất thường".
   - S3, điểm hai phía: |s - trung vị của s trên cửa sổ hiệu chuẩn khoẻ|.
   Không thay cách chấm chính bằng cách chấm phụ cho riêng một model.
3. **Nguồn gốc của S2.** Một lượt S2 trên checkpoint q1350 của QUGS A đã được xem trên cửa sổ test (AUROC TranAD 0,76, ModernTCN 0,79, ScatterAD 0,35, CNN-AE 0,41, TimesNet 0,89, CLMM-Net 0,91). Đây là kết quả thăm dò. Lượt q1370 là lần đầu đánh giá S2 trên HellBridge và trên model huấn luyện lại; chỉ kết luận có lợi khi cải thiện xuất hiện trên cả hai bộ dữ liệu, ở cả recall và tỉ lệ báo động giả tại ngưỡng khoẻ chứ không chỉ ROC-AUC.
4. **Đối chứng có trong mọi bảng.**
   - Detector chỉ dùng năng lượng: điểm = log E của cửa sổ.
   - Detector ngẫu nhiên: điểm ngẫu nhiên đều với seed cố định.
   - Relative Energy (giữ nguyên).
   - AU-PR được đọc so với mức nền theo tỉ lệ lớp (QUGS A 352/400 = 0,88; HellBridge 640/720 = 0,89).
5. **Chỉ số.** ROC-AUC, AU-PR, partial AUC đến FPR 0,05 (chuẩn hoá McClish), balanced accuracy, precision, recall, F1, recall tại FPR <= 5% và tỉ lệ báo động giả tại ngưỡng khoẻ, trung bình và SD mẫu qua các seed.
6. **Local Scan trên baseline (ablation).** Khối Local Scan, cùng hằng số như trong CLMM-Net, áp dụng cho sai số tái tạo theo kênh của các baseline theo kênh (ModernTCN, TranAD, CNN-AE). Đây là hàng riêng và không thay baseline nào.
7. **Cùng ngân sách.** CLMM-Net, TimesNet và mọi baseline dùng cùng giới hạn 50 epoch với dừng sớm, cùng batch, cùng mười seed và cùng cửa sổ hiệu chuẩn. Không chọn siêu tham số bằng cửa sổ test. Nếu thêm lưới siêu tham số sau này, chọn chỉ theo loss validation khoẻ và CLMM-Net nhận cùng lưới.

Các thất bại (cách chấm phụ làm giảm ROC-AUC, đối chứng ngang CLMM-Net) được ghi vào NEGATIVE_RESULTS.md.

Tình trạng triển khai Bổ sung 1 (`src/clmm_timesnet/score_views.py`, cờ `--views`, mặc định bật): đã có S2, S3, hai đối chứng năng lượng và ngẫu nhiên, pAUC 0,05 và balanced accuracy có sẵn; đã qua kiểm tra tổng hợp (điểm gốc không đổi khi có hoặc không có hook). Các view được ghi như method phụ `<tên>__s2`, `<tên>__s3`, cùng `energy_only` và `random`, trong cùng `scores.csv.gz` và bảng metric. Quy tắc 6 (Local Scan trên baseline theo kênh) chưa làm vì baseline chưa trả sai số theo kênh; vẫn chờ. Chưa huấn luyện hay chấm điểm gì bằng code này.
