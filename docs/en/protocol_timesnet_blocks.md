# Protocol: TimesNet with re-injected sensor levels and sensor attention (locked before the run)

## Diagnosis

The vendored TimesNet (`third_party/timesnet/TimesNet.py`, `anomaly_detection`, lines 165-170)
normalises every channel of every window by its own mean and standard deviation before the
network sees it (the normalisation of the Non-stationary Transformer), and restores them only at
the output. The network therefore never sees how vibration energy is distributed over the
sensors. That distribution is what the strongest detector on a new session uses: pooled
transmissibility PCA-SPE (damage AUC 0.654 against 0.556 for TimesNet, commit 96a9cab).

## Blocks

Notation: input window x in R^{T x C} (T = 1,024 samples, C = 40 sensors) after bandpass_rms and
the fit z-score. TimesNet computes mu_c = mean_t x_tc, sigma_c = sqrt(var_t x_tc + 1e-5),
x~_tc = (x_tc - mu_c) / sigma_c, then h_0 = Embed(x~), h_l = LayerNorm(TimesBlock_l(h_{l-1})) for
l = 1, 2, y~ = Proj(h_2), and the reconstruction y_tc = y~_tc sigma_c + mu_c.

**Block 1, `destat`: re-inject the removed sensor levels.** Adapted from the de-stationary
factors of the Non-stationary Transformer (Liu et al., NeurIPS 2022), which learn from the
removed statistics and feed them back into the network. TimesNet has no attention to rescale, so
the statistics condition the hidden states by feature-wise affine modulation (FiLM; Perez et al.,
AAAI 2018):

- relative log level r_c = log sigma_c - (1/C) sum_c' log sigma_c' (the common excitation level
  cancels; what remains is how energy is shared among sensors);
- [gamma_l, beta_l] = MLP(r), MLP = Linear(C, 64) - GELU - Linear(64, 2 d L), last layer
  initialised to zero (d = 64 model width, L = 2 layers);
- after each layer: h_l <- h_l (1 + gamma_l) + beta_l, broadcast over time.

**Block 2, `itrans`: attention across sensors.** From iTransformer (Liu et al., ICLR 2024):
each sensor's whole normalised series is one token.

- tokens e_c = W_in x~_{:,c} + b_in in R^64 (W_in: 64 x 1,024);
- one Transformer encoder layer over the C tokens (4 heads, feed-forward 128, dropout 0.1,
  pre-norm, no positional or sensor embedding, as in iTransformer);
- back to time: delta_{:,c} = W_out e'_c (W_out: 1,024 x 64, initialised to zero), and
  x~ <- x~ + delta before the TimesNet embedding.

Both blocks start as the identity, so at step 0 every arm is the base TimesNet. The training loss
stays the reconstruction MSE (1/TC) sum (x_tc - y_tc)^2, which is also the anomaly score.

## Fixed settings and arms

Layout and folds of `multi_session.py`; TimesNet source commit 09d81a4, bandpass_rms, 1,000
updates of 64 windows, fp16 on CUDA with fp32 fallback, AdamW 1e-3, seed 20270905. Threshold:
95th percentile of the sibling recording's calibration windows.

| Arm | Blocks | Training pool |
|---|---|---|
| `base` | none (rerun of the comparator) | sibling healthy recording |
| `destat` | 1 | sibling |
| `itrans` | 2 | sibling |
| `both` (primary) | 1 and 2 | sibling |
| `both_pooled` | 1 and 2 | nine other healthy recordings |

## Decision rule

`both` counts as an improvement if its mean damage AUC against the new session over ten folds is
at least 0.03 above `base` in the same run, and its mean over the two P2_NM_Z folds is at least
0.718. Other arms are ablations. A pass is provisional until repeated on Z24 (protocol v3.1). A
failure goes to `NEGATIVE_RESULTS.md`.

## Tiếng Việt

**Chẩn đoán:** TimesNet chuẩn hóa từng kênh của từng cửa sổ theo trung bình và độ lệch chuẩn của chính nó trước khi đưa vào mạng, chỉ trả lại ở đầu
ra. Mạng không bao giờ thấy năng lượng phân bố giữa các sensor thế nào, trong khi đó chính là thông tin detector transmissibility dùng (0,654 so với 0,556).

**Khối 1 (`destat`), đưa lại mức năng lượng tương đối của sensor** (phỏng theo de-stationary factors của Non-stationary Transformer, điều kiện hóa bằng FiLM):
r_c = log σ_c − trung bình theo sensor của log σ; [γ_l, β_l] = MLP(r); sau mỗi lớp h_l ← h_l(1 + γ_l) + β_l. Lớp cuối MLP khởi tạo bằng 0.

**Khối 2 (`itrans`), attention giữa các sensor** (iTransformer): mỗi sensor là một token e_c = W_in x̃_c; một lớp Transformer trên 40 token; trả về miền thời
gian δ_c = W_out e'_c (W_out khởi tạo bằng 0), cộng vào x̃ trước embedding của TimesNet.

Cả hai khối bắt đầu như hàm đồng nhất. Loss và điểm bất thường vẫn là MSE tái tạo. Nhánh: `base`, `destat`, `itrans`, `both` (chính), `both_pooled` (9 recording).
**Luật:** `both` phải cao hơn `base` cùng lượt ít nhất 0,03 AUC trung bình 10 fold và ≥ 0,718 trên P2_NM_Z. Đạt thì vẫn cần xác nhận trên Z24.
