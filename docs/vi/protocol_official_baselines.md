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
