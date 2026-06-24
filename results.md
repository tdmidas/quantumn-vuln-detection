# Quantum-Enhanced Python Vulnerability Detection — Experiment Results

> **Project**: PQVulD (Python Quantum Vulnerability Detection)
> **Dataset**: PyCode-Vul (`S-AIR-L/PyCode-Vul` trên HuggingFace)
> **Code graph**: **Joern CPG** (4 lớp AST/CFG/DDG/CDG) 
> **Embedding backbone**: GraphCodeBERT (`microsoft/graphcodebert-base`, 768-d, max_length=256)
> **Quantum simulator**: PennyLane `default.qubit` (statevector, CPU, backprop) cho VQC;
> `lightning.qubit` cho kernel statevectors
> **Protocol**: **Full data, stratified 70/15/15** (không few-shot, không subsample)
> **Framework**: PyTorch (CUDA) + PyTorch Geometric + PennyLane + scikit-learn


---

## Mục lục

1. [Dataset — PyCode-Vul](#1-dataset--pycode-vul)
2. [Biểu diễn code (Joern CPG + GraphCodeBERT)](#2-biểu-diễn-code)
3. [Cấu hình chung các thực nghiệm](#3-cấu-hình-chung)
4. [Kết quả — PAG-Vul ± Quantum Cross-Attention](#4-kết-quả--pag-vul--quantum-cross-attention)
5. [Các thực nghiệm khác (đang chạy)](#5-các-thực-nghiệm-khác-đang-chạy-)

---

## 1. Dataset — PyCode-Vul

Hàm Python có/không lỗ hổng, kèm bản vá (fix) tương ứng. Load từ 2 CSV (train/test) trên HuggingFace,
hợp nhất tên cột khác nhau về một schema chung.

### Các field gốc (raw CSV)

| Field gốc | Ý nghĩa |
|---|---|
| `vulnerable_function_source` (train) / `function_code` (test) | mã nguồn hàm |
| `label` (train) / `class` (test) | nhãn 0/1 (1 = có lỗ hổng) |
| `patched_function_source` | mã hàm sau khi vá |
| `repo` | repo nguồn |
| `predicted_cwe_ids` | (các) CWE dự đoán |
| `cve_ids`, `cwe_ids`, `sha`, `file_path`, `__source_file` | metadata bổ sung |

### Schema hợp nhất (sau `data.load()`)

| Field | Nguồn | Dùng ở đâu |
|---|---|---|
| **`code`** | mã hàm | **→ Joern CPG + GraphCodeBERT embedding** (đầu vào chính của mọi model) |
| **`label`** | nhãn 0/1 | **→ target phân loại** |
| **`cwe`** | `predicted_cwe_ids` | → zero-day (leave-one-CWE-out) + prototype bank của PAG-Vul |
| `patch` | `patched_function_source` | → cặp fix (vuln/patched) cho phân tích contrastive |
| `has_pair` | suy ra | True nếu có cặp fix thật (code ≠ patch, cả hai tồn tại) |
| `repo` | repo | kiểm soát leakage (leave-repos-out) |
| `uid` | sinh ra | khóa ổn định để map sang Joern CPG |

### Thống kê

| | Giá trị |
|---|---|
| Tổng số hàm (sau làm sạch) | **17,756** |
| Phân bố nhãn | ~**44% positive** (gần cân bằng) — neg 9,909 / pos 7,847 |
| Số repo | 15 |
| Cặp fix thật (`has_pair`) | 14,042 |
| Top CWE | CWE-259 (hardcoded creds), CWE-89 (SQLi), CWE-79 (XSS), CWE-330 (weak random), CWE-327 (weak crypto), CWE-78 (OS cmd inj), CWE-94 (code inj), CWE-20 (input validation) |

### Chia tập — stratified 70/15/15 (toàn bộ data)

Gộp tất cả 17,756 hàm rồi chia **stratified theo nhãn** (`data.split_3way`, seed=0):

| Fold | Số mẫu | Pos-rate |
|---|---|---|
| **train** | **12,429** | 0.442 |
| **val** | **2,663** | 0.442 |
| **test** | **2,664** | 0.442 |

> Không subsample, không balanced 50/50, không few-shot. Mỗi thực nghiệm dùng toàn bộ fold;
> kích thước hiệu dụng nhỏ hơn chút do một số hàm không dựng được CPG/đồ thị < 2 node.

---

## 2. Biểu diễn code

### Code Property Graph (CPG) — Joern thật, 4 lớp

CPG được trích từ **Joern** (`all.cpg.bin`, parse toàn bộ 17,698 hàm), **không** dùng CPG Python tự chế.

| Lớp cạnh | Nguồn | Số cạnh (toàn dataset) |
|---|---|---|
| **AST** (syntax) | Joern | 11,977,118 |
| **CFG** (control flow) | Joern `CfgCreationPass` | 10,263,672 |
| **DDG** (data dependence / reaching-def) | Joern `OssDataFlow` overlay | 6,345,121 |
| **CDG** (control dependence, post-dominator Ferrante) | tính từ CFG | 3,095,220 |

- **Coverage**: 17,698 / 17,756 = **99.7%** (58 hàm Joern không parse được → bỏ).
- Node: trung bình **342 node/đồ thị** (min 15, max 14,507); **17 loại node** semantic (METHOD, CALL, IDENTIFIER, CONTROL_STRUCTURE, LITERAL, ...).
- Pipeline build: `tools/export_cpg_full.sc` (Joern Scala: `CpgLoader.load` → detach METHOD_REF hỏng → `CfgCreationPass` → `OssDataFlow` → dump TSV) → `pqvuld/joern_cpg.py` (parse TSV → cache numpy gọn `joern_cpg_compact.pkl` ~285MB, dựng `networkx` on-demand qua `JCPG.get(uid)`).

### Quantum Walk Signature (CTQW)
- Hamiltonian `H = A + diag(potential)`, potential = hash(node_label) mod 997 (lấy từ Joern CPG).
- CTQW: `amp = V²·exp(-i·w·t)`, return-prob `|amp|²` vs heat-diffusion cổ điển `V²·exp(-w·t)` (cùng H).
- 8 time-steps ∈ [0.2, 4.0] × 7 features (mean, std, 5 percentiles) + graph size → **57-d vector**. `MAX_NODES=400`.

### Quantum Kernel (IQP feature map)
- `n_qubits=8`, `reps=2`. Feature map `[H→RZ(x)]ⁿ → CNOT ring → RZ((π−xᵢ)(π−xᵢ₊₁))` × 2.
- Fidelity kernel `K(x,y)=|⟨φ(y)|φ(x)⟩|²`; trích statevector 1 lần/sample (O(N) sims) rồi Gram = `|S·S†|²`.
- **PQK** (projected): Bloch features per-qubit `⟨X⟩,⟨Y⟩,⟨Z⟩` → 24-d → RBF (tránh exponential concentration).

---

## 3. Cấu hình chung

| Tham số | Giá trị |
|---|---|
| **Split** | full 70/15/15 stratified (`split_3way`, seed=0) |
| **Đồ thị** | Joern CPG 4 lớp (qua `JCPG.get(uid)`) |
| **VQC device** | `default.qubit` + backprop, trên **CPU** (vector hóa batch — nhanh hơn GPU cho mạch nhỏ 6-8 qubit) |
| **Phần cổ điển** (GAT/CNN/encoder) | **GPU** (cuda) nếu có |
| **Kernel statevectors** | `lightning.qubit` (C++ CPU) |
| **EPOCHS** (qgat, qcnn) | 30 |
| **SEEDS** | 1 (`[0]`) |
| **PAG-Vul epochs** | encoder + head (xem mục 4) |
| Optimizer | Adam, lr=5e-3 (NN) / 1e-3 (PAG heads), weight_decay=1e-4 |
| Loss | CrossEntropy + class weights (auto-balanced) |
| Best-model selection | Val F1 |

> **Vì sao quantum chạy CPU, không GPU?** VQC chỉ 6-8 qubit nhưng chạy trên batch cực lớn (hàng nghìn
> mạch/batch). `default.qubit` vector hóa cả batch thành 1 phép tensor → nhanh. `lightning.gpu` lặp
> từng mạch → treo. GPU quantum chỉ thắng với ÍT mạch LỚN (>20 qubit), mà tăng qubit lại gây barren
> plateaus. Phần cổ điển vẫn dùng GPU.

---

## 4. Kết quả — PAG-Vul ± Quantum Cross-Attention

### Kiến trúc
CPG → **GAT Encoder** (D_EMB=32, HID=64, HEADS=4, 2 lớp, D_Q=128) → global mean pool → query `q`.
**Prototype bank** = KMeans centroids (top-6 CWE × 3 + 4 normal = **22 prototype**), tính từ training query.
Chèn quantum vào đúng **slot similarity của cross-attention**:
- **Classical**: `A = softmax(QKᵀ/√d)` với Wq,Wk,Wv học được.
- **Quantum**: `A = softmax(QuantumKernel(q, M)/τ)` (fidelity hoặc projected), τ học được.

Encoder **freeze** sau khi train, dùng chung cho tất cả variant → cô lập đúng cơ chế attention.

### Config (run hiện có)
| | |
|---|---|
| Module | `pagvul.py` |
| Sizes (train/val/test) | **12,383 / 2,656 / 2,659** (full 70/15/15) |
| N_QUBITS | 8 |
| Encoder | 40 epoch · Head | 120 epoch *(run trước khi hạ về 30 — code hiện tại 30/30, chạy lại để đồng bộ)* |

### Kết quả (test set, full data, Joern CPG 4 lớp)

| Model | ACC | BAL_ACC | PREC | REC | F1 | MCC | AUROC | AUPR |
|-------|-----|---------|------|-----|-----|-----|-------|------|
| q-only (GAT baseline) | 0.768 | 0.762 | 0.747 | 0.716 | **0.731** | **0.527** | 0.835 | 0.832 |
| Classical PAG-Vul | 0.766 | 0.760 | 0.752 | 0.702 | 0.726 | 0.524 | 0.835 | 0.833 |
| Quantum PAG-Vul (fidelity) | 0.765 | 0.760 | 0.740 | 0.720 | 0.729 | 0.521 | **0.836** | 0.833 |
| Quantum PAG-Vul (projected) | 0.764 | 0.760 | 0.737 | 0.725 | **0.731** | 0.521 | 0.835 | 0.832 |

> **Nhận xét (trung thực)**: trên **full data + Joern CPG thật**, quantum cross-attention (fidelity/projected)
> **hòa** với classical attention — mọi chênh lệch đều **< 0.01** (trong nhiễu). Cả ba biến thể cross-attention
> cũng **không vượt** baseline `q-only` (chỉ GAT). → **Không có lợi thế lượng tử** trên bài toán/dữ liệu này.
> AUROC/AUPR ~0.835 là mức khá tốt cho vuln detection Python thực tế. (1 seed nên chưa có std.)

---


### Chạy thực nghiệm
```bash
python -m pqvuld.pagvul         # PAG-Vul ± quantum cross-attention   (✅ đã chạy)
python -m pqvuld.qgat           # Quantum GAT vs Classical GAT
python -m pqvuld.qcnn           # QCNN vs Classical CNN
python -m pqvuld.pipeline       # MAIN (6 model) + Zero-Day
python -m pqvuld.exp_pqk        # PQK vs classical RBF
```
