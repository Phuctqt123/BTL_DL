# Init-Corrected WUDI — kết quả thực nghiệm (Flan-T5-base, 8 LoRA GLUE)

## 1. Ý tưởng
WUDI / SWUDI (merge không dùng dữ liệu) giả định *các hàng của task vector nằm trong không gian đầu vào của task*,
nên dùng `τᵢᵀτᵢ` thay cho ma trận hiệp phương sai đầu vào. Với LoRA, `τᵢ = s·Bᵢ·Aᵢ` và `Aᵢ = A₀ + ΔAᵢ`, trong đó
`A₀` là **khởi tạo ngẫu nhiên** (gần như không đổi khi train). Đo trên 8 adapter với A₀ chính xác: trung bình **56%**
năng lượng của τ nằm trong không gian hàng (16 chiều) của A₀, so với ~2% nếu đó là một không gian con ngẫu nhiên bất kỳ
(SST2/QQP/QNLI ~0.7, STSB 0.37) → proxy của WUDI bị chi phối mạnh bởi nhiễu khởi tạo.

**Init-Corrected WUDI (ICW):** giữ nguyên loss + bộ giải SWUDI-A (cắt top-K theo quy tắc psqrt), chỉ đổi Gram proxy:

    G_i = ½ · τᵢᵀτᵢ/‖τᵢ‖²  +  ½ · PᵢᵀPᵢ/‖Pᵢ‖²,   Pᵢ = s·Bᵢ·(Aᵢ − A₀)
    base point θ₀ = mean(τᵢ)  (SWUDI dùng sum — với proxy mới, sum làm sụp model)

Không thêm siêu tham số học được; β = ½ là trung bình đều hai proxy (β=0.25 và 0.5 tương đương trên dev).

**A₀ chính xác:** tái tạo được bằng cách replay khởi tạo PEFT với `torch.manual_seed(42)`
(mỗi module q,v theo thứ tự: `Linear(in,r)` → `Linear(r,out)` → kaiming lại A). cos(A₀, mean Aᵢ) = 0.974 trên 72 layer
→ **cả 8 adapter FusionBench dùng chung seed 42**. Dùng A₀ ước lượng bằng trung bình các Aᵢ thì sụp (75.4).

## 2. Giao thức chống overfit
- Tập validation GLUE chia cố định (stratified, seed 2026) thành **dev** (chọn mọi thiết kế/siêu tham số, tối đa 1000 mẫu/task)
  và **test** (nửa còn lại, không cap). `splits.json`.
- 60+ cấu hình chỉ chạy trên dev. Test được xem **2 lần**: (1) ICW β=1 (đã chốt trước), (2) bản lai β=½ (chọn trên dev
  nhờ thí nghiệm 10 tổ hợp 4-task trên dev, thắng 8/10).
- Mọi số kèm paired bootstrap (1000 lần, `compare.py`). "Full" = toàn bộ validation (giao thức FusionBench, để so với paper).

## 3. Kết quả chính (FusionBench avg; STSB = Spearman, còn lại accuracy)

| Phương pháp | dev | **test** | full | ghi chú |
|---|---:|---:|---:|---|
| Pretrained | 75.73 | 75.96 | 75.74 | |
| Task Arithmetic (λ=0.3) | 76.41 | 78.51 | 77.39 | khớp paper 77.39 |
| TSV-M | 81.15 | 83.87 | 82.41 | |
| WUDI-Spec (Tikhonov, nhóm) | 81.90 | 84.07 | 82.89 | |
| **SWUDI-A** (Wei et al. 2026) | 81.85 | 84.38 | **83.00** | paper báo 82.98 |
| ICW β=1 | 82.46 | 84.85 | 83.51 | |
| **ICW β=½ (đề xuất)** | **82.55** | **85.03** | **83.71** | |
| LoRA riêng từng task (trần) | 83.42 | 85.92 | 84.64 | |

Bootstrap ICW β=½ − SWUDI-A: **test +0.66 [+0.04, +1.29], P=0.983**; **full +0.71 [+0.26, +1.18], P=0.997**.
Theo task (full): MNLI +3.07*, QNLI +1.23*, QQP +0.61*, MRPC −0.49, RTE +0.36, SST2 +0.46, STSB +0.29, CoLA +0.19 (* CI không chứa 0).
So với WUDI-Spec của nhóm: test +0.96 [+0.42, +1.54]. So với TSV-M: test +0.99 → +1.2.

## 4. Ablation (test)
| Biến thể | test | kết luận |
|---|---:|---|
| SWUDI-A, chỉ đổi base point → mean | 83.87 | gain không đến từ base point |
| ICW với A₀ = mean(Aᵢ) | 75.36 | phải dùng A₀ chính xác (mean xoá cả phần drift chung có ích) |
| ICW proxy ΔAᵀΔA (không trọng số B) | 84.72 | proxy theo τ (có B) tốt hơn chút |
| SWUDI-A + LiNeS (0.3→1) | 84.52 | LiNeS giúp SWUDI-A nhưng không cộng thêm với ICW (dev) |

## 5. Độ bền theo tổ hợp task (4 trên 8, chọn ngẫu nhiên seed 7)
Test, ICW β=½ − SWUDI-A trên 6 tổ hợp: −0.24, +1.03, +0.42, +1.10, −0.17, +0.21 → thắng 4/6, TB +0.39.
Dev (10 tổ hợp): thắng 8/10, TB +0.43.

## 6. Tổng quát hoá: Flan-T5-large (không tune gì, áp nguyên cấu hình từ base; full validation)
Bộ adapter `tanganke/flan-t5-large_glue-*_lora-16` cũng dùng seed 42 (cos replay = 0.984).

| Phương pháp | full |
|---|---:|
| Pretrained | 82.08 |
| Task Arithmetic (0.3) | 87.30 |
| WUDI-Spec (Tikhonov) | 88.27 |
| TSV-M | 88.32 |
| SWUDI-A | 88.33 |
| ICW β=1 | 88.74 |
| **ICW β=½** | **88.77** |
| LoRA riêng (trần) | 89.65 |

ICW β=½ − SWUDI-A: **+0.44 [−0.02, +0.90], P=0.967**. Theo task: MNLI +3.13*, STSB +1.34*, QQP +0.61*, QNLI +0.60*,
RTE −1.08, MRPC −0.49, CoLA −0.38, SST2 −0.23. Cùng quy luật như base (MNLI/QNLI/QQP tăng, MRPC/RTE giảm nhẹ).

## 7. Hạn chế (ghi trung thực)
- Hai model cùng họ (Flan-T5 base/large) trên GLUE; chưa thử decoder-only LLM hay vision.
- Cần biết seed khởi tạo (hoặc A₀) của LoRA; với adapter không rõ nguồn thì phải tìm seed như mục 1, không phải lúc nào cũng làm được.
- Gain tập trung ở MNLI/QNLI/QQP; MRPC có xu hướng giảm nhẹ ở một số tổ hợp.
- Test được xem 2 lần (đã nêu ở mục 2).

## 8. Tái lập
- Code: `src/` (data, evaluate, methods, adapters), `kaggle/build_kernel.py` + `kaggle/runner_template.py` (chạy trên Kaggle T4),
  `run_jobs.py` (local), `compare.py` (bootstrap). Job lists: `kaggle/jobs_*.json`. Kết quả + dự đoán từng mẫu: `results/{dev,test,full}/`.
- Phương pháp đề xuất: `methods.icw_mix(beta=0.5, init="mean")` với `A0` từ seed-42 replay (`runner_template.py`, khối "A0 exact").
