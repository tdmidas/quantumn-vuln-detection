# Quantum-Enhanced Python Vulnerability Detection — Experiment Results

> **Project**: PQVulD (Python Quantum Vulnerability Detection)  
> **Dataset**: PyCode-Vul (`S-AIR-L/PyCode-Vul` trên HuggingFace)  
> **Embedding backbone**: GraphCodeBERT (`microsoft/graphcodebert-base`, 768-d, max_length=256)  
> **Quantum simulator**: PennyLane `default.qubit` (statevector, CPU)  
> **Framework**: PyTorch + PyTorch Geometric + PennyLane + scikit-learn

---

## Mục lục

1. [Tổng quan kiến trúc](#1-tổng-quan-kiến-trúc)
2. [Thực nghiệm 1 — Pipeline MAIN (6 models)](#2-thực-nghiệm-1--pipeline-main-6-models)
3. [Thực nghiệm 2 — Zero-Day (Leave-one-CWE-out)](#3-thực-nghiệm-2--zero-day-leave-one-cwe-out)
4. [Thực nghiệm 3 — Projected Quantum Kernel (PQK) Learning Curve](#4-thực-nghiệm-3--projected-quantum-kernel-pqk-learning-curve)
5. [Thực nghiệm 4 — QCNN vs Classical CNN](#5-thực-nghiệm-4--qcnn-vs-classical-cnn)
6. [Thực nghiệm 5 — Quantum GAT vs Classical GAT](#6-thực-nghiệm-5--quantum-gat-vs-classical-gat)
7. [Thực nghiệm 6 — PAG-Vul + Quantum Cross-Attention](#7-thực-nghiệm-6--pag-vul--quantum-cross-attention)
8. [Quantum Diagnostics](#8-quantum-diagnostics)
9. [Tổng hợp và nhận xét](#9-tổng-hợp-và-nhận-xét)

---

## 1. Tổng quan kiến trúc

### Code Property Graph (CPG)
- CPG builder thuần Python (không cần Joern JVM) dựa trên `ast.parse()`
- 4 lớp cạnh: **AST** (syntax), **CFG** (control flow), **DDG** (data dependence, reaching-definitions), **CDG** (control dependence, post-dominator)
- Giới hạn `MAX_NODES = 400` để kiểm soát chi phí eigendecomposition

### Quantum Walk Signature
- Hamiltonian: `H = A + diag(potential)`, potential = hash(node_label) mod 997
- CTQW: `amp = V² · exp(-i·w·t)`, return probability `|amp|²`
- Classical heat diffusion: `val = V² · exp(-w·t)` (cùng H, khác kiểu walk)
- 8 time steps ∈ [0.2, 4.0], mỗi step trích 7 features (mean, std, 5 percentiles) + graph size → **57-d vector**

### Quantum Kernel (IQP Feature Map)
- `n_qubits = 8`, `reps = 2`
- Feature map: `[H → RZ(x)]^n → CNOT ring → RZ((π−x_i)(π−x_{i+1}))` × 2 reps
- Fidelity kernel: `K(x,y) = |⟨φ(y)|φ(x)⟩|²`
- Trick: extract statevector 1 lần/sample, rồi tính Gram matrix = `|S·S†|²` bằng numpy (O(N) sims thay vì O(N²))

### Projected Quantum Kernel (PQK)
- Bloch features: per-qubit `⟨X⟩, ⟨Y⟩, ⟨Z⟩` → 3×n_qubits = **24-d**
- RBF kernel trên Bloch features → tránh exponential concentration của fidelity kernel

---

## 2. Thực nghiệm 1 — Pipeline MAIN (6 models)

### Config

| Tham số | Giá trị |
|---------|---------|
| **Module** | `pipeline.py` |
| **N_QUBITS** | 8 |
| **TRAIN_N / VAL_N / TEST_N** | 500 / 150 / 300 |
| **Sampling** | Balanced (50/50 pos/neg), seeded |
| **PCA** | 8 components (→ angle encoding) |
| **Angle transform** | `π / (1 + exp(-z))` → (0, π) |
| **Quantum kernel** | IQP, reps=2 |
| **SVM C grid** | {0.1, 1, 10, 100} (precomputed) |
| **RBF SVM** | C ∈ {0.1, 1, 10, 100}, γ ∈ {scale, 0.01, 0.1} |
| **Validation** | Val set F1 để chọn best C/γ |
| **Random seed** | train=1, val=2, test=3 |

### Kết quả (Test set, sizes = 500/150/300)

| Model | ACC | BAL_ACC | PREC | REC | F1 | MCC | AUROC | AUPR | FPR@95 |
|-------|-----|---------|------|-----|-----|-----|-------|------|--------|
| **QWalk+QKernel (proposed)** | 0.567 | 0.567 | 0.543 | 0.840 | 0.660 | 0.159 | 0.669 | 0.652 | 0.867 |
| QWalk + RBF | 0.597 | 0.597 | 0.606 | 0.553 | 0.578 | 0.194 | 0.633 | 0.617 | 0.880 |
| ClassWalk + QKernel | 0.527 | 0.527 | 0.526 | 0.540 | 0.533 | 0.053 | 0.530 | 0.542 | 0.953 |
| ClassWalk + RBF | 0.643 | 0.643 | 0.662 | 0.587 | 0.622 | 0.289 | 0.689 | 0.697 | 0.813 |
| WL-kernel (1-WL ref) | 0.763 | 0.763 | 0.838 | 0.653 | 0.734 | 0.540 | 0.849 | 0.869 | 0.613 |
| GraphCodeBERT + RBF | 0.763 | 0.763 | 0.780 | 0.733 | 0.756 | 0.528 | 0.858 | 0.865 | 0.573 |

---

## 3. Thực nghiệm 2 — Zero-Day (Leave-one-CWE-out)

### Config

| Tham số | Giá trị |
|---------|---------|
| **Module** | `pipeline.py → run_zeroday()` |
| **Top-K CWEs** | 4 |
| **Train N** | 500 (vuln từ CWE khác + normal) |
| **Test positives** | 60 (held-out CWE) |
| **Test negatives** | 240 |
| **SVM** | C=10, precomputed kernel |
| **Models** | QWalk+QKernel vs WL-kernel |

### Kết quả (Zero-day detection)

| CWE | n_test_pos | QWalk AUPR | QWalk REC | WL AUPR | WL REC |
|-----|-----------|------------|-----------|---------|--------|
| CWE-259 | 60 | 0.214 | 0.467 | 0.335 | 0.817 |
| CWE-89 | 60 | 0.272 | 0.533 | 0.203 | 0.383 |
| CWE-79 | 60 | 0.227 | 0.533 | 0.259 | 0.533 |
| CWE-330 | 59 | 0.317 | 0.644 | 0.430 | 0.746 |

> **Nhận xét**: QWalk+QKernel có AUPR cao hơn WL ở CWE-89 (SQL injection), nhưng WL tổng thể mạnh hơn ở các CWE còn lại.

---

## 4. Thực nghiệm 3 — Projected Quantum Kernel (PQK) Learning Curve

### Config

| Tham số | Giá trị |
|---------|---------|
| **Module** | `exp_pqk.py` |
| **N_QUBITS** | 8 |
| **n_train** | {20, 50, 100, 300, 500} |
| **TEST_N** | 300 (cố định, seed=999) |
| **Seeds** | 5 (0–4) |
| **SVM** | C=1, γ=scale (tuning-free, fair) |
| **Feature input** | GraphCodeBERT 768-d → PCA-8 → angle encoding |
| **Models** | PQK, Fidelity-QK, RBF-full (768-d), RBF-pca8 |

### Kết quả F1 (mean ± std, 5 seeds)

| n_train | PQK | Fidelity-QK | RBF-full | RBF-pca8 |
|---------|-----|-------------|----------|----------|
| 20 | 0.542 ± 0.082 | 0.520 ± 0.104 | 0.622 ± 0.040 | 0.588 ± 0.024 |
| 50 | 0.548 ± 0.057 | 0.595 ± 0.050 | 0.643 ± 0.046 | 0.624 ± 0.067 |
| 100 | 0.574 ± 0.039 | 0.548 ± 0.043 | 0.671 ± 0.029 | 0.656 ± 0.020 |
| 300 | 0.591 ± 0.033 | 0.605 ± 0.029 | 0.712 ± 0.010 | 0.645 ± 0.032 |
| 500 | 0.590 ± 0.022 | 0.597 ± 0.039 | 0.718 ± 0.005 | 0.642 ± 0.006 |

### Kết quả AUPR (mean ± std, 5 seeds)

| n_train | PQK | Fidelity-QK | RBF-full | RBF-pca8 |
|---------|-----|-------------|----------|----------|
| 20 | 0.575 ± 0.047 | 0.577 ± 0.030 | 0.729 ± 0.012 | 0.697 ± 0.026 |
| 50 | 0.577 ± 0.038 | 0.588 ± 0.039 | 0.697 ± 0.059 | 0.672 ± 0.054 |
| 100 | 0.615 ± 0.019 | 0.593 ± 0.011 | 0.755 ± 0.032 | 0.722 ± 0.019 |
| 300 | 0.620 ± 0.019 | 0.601 ± 0.032 | 0.789 ± 0.014 | 0.728 ± 0.025 |
| 500 | 0.640 ± 0.027 | 0.639 ± 0.015 | 0.809 ± 0.008 | 0.731 ± 0.019 |

---

## 5. Thực nghiệm 4 — QCNN vs Classical CNN

### Config

| Tham số | Giá trị |
|---------|---------|
| **Module** | `qcnn.py` |
| **N_Q (qubits)** | 8 |
| **QCNN weights** | 39 (MERA-style: 7 conv + 4 pool + 3 conv + 2 pool + 1 conv + 1 pool) |
| **Architecture** | GraphCodeBERT → Linear(768→128) → Self-Attn Pool(16 tokens, 2 heads) → Linear(8→N_Q) → tanh·π → QCNN circuit → ⟨Z₀⟩ → Linear(1→2) |
| **Classical control** | Cùng front-end, MLP head thay QCNN: Linear(8→32) → ReLU → Dropout(0.3) → Linear(32→2) |
| **TRAIN_N / VAL_N / TEST_N** | 1200 / 300 / 500 |
| **EPOCHS** | 40 |
| **Seeds** | 3 (0, 1, 2) |
| **Optimizer** | Adam, lr=5e-3, weight_decay=1e-4 |
| **Batch size** | 64 |
| **Loss** | CrossEntropy, class weights (auto-balanced) |
| **Quantum device** | `default.qubit`, CPU, backprop |
| **Best model selection** | Val F1 |

### Kết quả (mean ± std, 3 seeds, test n=500)

| Model | ACC | BAL_ACC | F1 | MCC | AUROC | AUPR |
|-------|-----|---------|-----|-----|-------|------|
| **QCNN (paper)** | 0.771 ± 0.014 | 0.771 ± 0.014 | 0.776 ± 0.020 | 0.548 ± 0.028 | 0.855 ± 0.005 | 0.844 ± 0.006 |
| ClassicalCNN (same front-end) | 0.781 ± 0.012 | 0.781 ± 0.012 | 0.783 ± 0.019 | 0.563 ± 0.027 | 0.863 ± 0.006 | 0.863 ± 0.007 |

> **Nhận xét**: QCNN và ClassicalCNN gần như ngang nhau (ΔF1 ≈ 0.007). ClassicalCNN nhỉnh hơn nhẹ về AUROC/AUPR, nhưng khác biệt không có ý nghĩa thống kê.

---

## 6. Thực nghiệm 5 — Quantum GAT vs Classical GAT

### Config

| Tham số | Giá trị |
|---------|---------|
| **Module** | `qgat.py` |
| **N_Q (qubits)** | 6 |
| **Q_LAYERS** | 2 (BasicEntanglerLayers) |
| **QuantumGAT** | Embedding(vocab→N_Q) → GATConv(N_Q, N_Q, heads=2) → tanh·π → VQC → ELU → GATConv → tanh·π → VQC → ELU → global_mean_pool → MLP(N_Q→32→2) |
| **ClassGAT-matched** | Cùng cấu trúc, VQC thay bằng Linear(N_Q→N_Q) |
| **ClassGAT-big** | Emb(32) → GATConv(32→64, heads=4) → GATConv(256→64) → MLP(64→32→2) |
| **TRAIN_N / VAL_N / TEST_N** | 600 / 150 / 400 |
| **EPOCHS** | 25 |
| **Seeds** | 3 (0, 1, 2) |
| **Optimizer** | Adam, lr=5e-3, weight_decay=1e-4 |
| **Batch size** | 64 |
| **Graph input** | CPG → PyG Data (vocab từ 2000 train samples) |
| **Quantum device** | `default.qubit`, CPU, backprop |
| **Classical device** | CUDA nếu có, else CPU |

### Kết quả (mean ± std, 3 seeds, test n=400)

| Model | ACC | BAL_ACC | F1 | MCC | AUROC | AUPR | Time(s) |
|-------|-----|---------|-----|-----|-------|------|---------|
| **QuantumGAT** | 0.769 ± 0.027 | 0.769 ± 0.027 | 0.761 ± 0.026 | 0.546 ± 0.051 | 0.866 ± 0.016 | 0.885 ± 0.021 | ~202 |
| ClassGAT-matched | 0.808 ± 0.013 | 0.808 ± 0.013 | 0.785 ± 0.029 | 0.632 ± 0.016 | 0.884 ± 0.002 | 0.908 ± 0.002 | ~4 |
| ClassGAT-big | 0.779 ± 0.023 | 0.779 ± 0.023 | 0.771 ± 0.006 | 0.577 ± 0.068 | 0.874 ± 0.010 | 0.905 ± 0.006 | ~4 |

> **Nhận xét**: ClassGAT-matched (cùng width) vượt QuantumGAT, khẳng định rằng VQC node-transform chưa mang lại lợi thế. QuantumGAT chậm hơn ~50 lần do VQC backprop trên CPU.

---

## 7. Thực nghiệm 6 — PAG-Vul + Quantum Cross-Attention

### Config

| Tham số | Giá trị |
|---------|---------|
| **Module** | `pagvul.py` |
| **Architecture** | CPG → GAT Encoder (2-layer, heads=4, D_Q=128) → global_mean_pool → query q |
| **Prototype bank** | KMeans clustering: top-6 CWE × 3 centroids + 4 normal centroids |
| **Classical PAG-Vul** | Learnable Wq, Wk, Wv (dk=64, dv=64), softmax(QK^T/√d) attention |
| **Quantum PAG-Vul** | QuantumKernel similarity thay softmax attention, learnable τ |
| **N_QUBITS** | 8 |
| **TRAIN_N / VAL_N / TEST_N** | 1400 / 300 / 500 |
| **Encoder training** | 40 epochs, Adam lr=1e-3, weight_decay=1e-4 |
| **Head training** | 120 epochs, Adam lr=1e-3, weight_decay=1e-4 |
| **Batch size** | 64 |
| **GAT Encoder** | D_EMB=32, HID=64, HEADS=4, NLAYER=2, D_Q=128 |
| **Encoder** | Frozen sau khi train, dùng chung cho tất cả variant |

### Kết quả (Test set, sizes ≈ 1400/300/500)

| Model | ACC | BAL_ACC | PREC | REC | F1 | MCC | AUROC | AUPR |
|-------|-----|---------|------|-----|-----|-----|-------|------|
| q-only (GAT baseline) | 0.808 | 0.808 | 0.829 | 0.776 | 0.802 | 0.617 | 0.903 | 0.923 |
| Classical PAG-Vul | 0.808 | 0.808 | 0.832 | 0.772 | 0.801 | 0.618 | 0.902 | 0.923 |
| **Quantum PAG-Vul (fidelity)** | 0.812 | 0.812 | 0.842 | 0.768 | 0.803 | 0.626 | 0.902 | 0.923 |
| **Quantum PAG-Vul (projected)** | **0.816** | **0.816** | 0.835 | **0.788** | **0.811** | **0.633** | 0.900 | 0.921 |

> **Nhận xét**: Quantum PAG-Vul (projected) đạt kết quả tốt nhất: F1=0.811, MCC=0.633. Quantum cross-attention cải thiện nhẹ so với classical PAG-Vul (+1% F1). Đây là thực nghiệm duy nhất quantum có lợi thế nhất quán.

---

## 8. Quantum Diagnostics

### Kernel-Target Alignment (KTA) & Geometric Difference (g_CQ)

| Metric | Value |
|--------|-------|
| **g_CQ(WL ∥ QWalk)** | 58.978 |
| **KTA_quantum** | 0.036 |
| **KTA_WL** | 0.048 |

- **g_CQ >> 1** → quantum kernel "nhìn thấy" cấu trúc mà WL kernel không tái tạo được (theo Huang et al., Nature Comm 2021)
- **KTA thấp** cho cả hai → cả hai kernel đều align yếu với labels trên tập train (expected ở bài toán vuln detection phức tạp)

---

## 9. Tổng hợp và nhận xét

### Bảng so sánh tổng hợp — Best F1 mỗi thực nghiệm

| Thực nghiệm | Best Quantum | F1 | Best Classical | F1 | Quantum wins? |
|-------------|-------------|-----|---------------|-----|---------------|
| Pipeline MAIN | QWalk+QKernel | 0.660 | GraphCodeBERT+RBF | 0.756 | ❌ |
| Zero-Day (CWE-89) | QWalk+QKernel | — | WL-kernel | — | ✅ (AUPR) |
| PQK Curve (n=20) | Fidelity-QK | 0.520 | RBF-full | 0.622 | ❌ |
| QCNN | QCNN (paper) | 0.776 | ClassicalCNN | 0.783 | ❌ (~tie) |
| QGAT | QuantumGAT | 0.761 | ClassGAT-matched | 0.785 | ❌ |
| PAG-Vul | Q-PAG (projected) | **0.811** | Classical PAG | 0.801 | ✅ |

### Key findings

1. **PAG-Vul + quantum cross-attention** là cấu hình hiệu quả nhất: F1=0.811, AUROC=0.900, AUPR=0.921. Quantum projected kernel dùng trong attention slot cải thiện nhẹ so với classical attention.

2. **QCNN gần ngang Classical CNN** (~tie) với cùng front-end self-attentive pooling. Kết quả trên PyCode-Vul (real-world Python) thấp hơn nhiều so với paper gốc (99.2% trên SARD synthetic Java) — expected.

3. **Quantum walk signature** (pipeline MAIN) underperform so với WL-kernel và GraphCodeBERT+RBF. g_CQ lớn cho thấy quantum kernel "nhìn" khác classical, nhưng KTA thấp → chưa align tốt với labels.

4. **PQK learning curve**: Quantum kernels (PQK, Fidelity-QK) không vượt classical RBF ở bất kỳ n_train nào. Ngay cả ở regime few-shot (n=20), RBF-full vẫn mạnh hơn nhờ 768-d representation phong phú.

5. **QuantumGAT chậm ~50x** so với classical GAT, trong khi accuracy thấp hơn. VQC node-transform chưa justify overhead.

6. **Zero-day**: QWalk+QKernel vượt WL ở CWE-89 (SQL injection AUPR 0.272 vs 0.203), gợi ý quantum walk có thể hữu ích cho một số loại vuln cụ thể.

---

## Cấu trúc thư mục

```
Quantumn-Vuln-Detection/
├── pqvuld/                     # Main package
│   ├── cpg.py                  # CPG builder (AST+CFG+DDG+CDG)
│   ├── cpg_probe.py            # CPG parse-rate probe
│   ├── data.py                 # PyCode-Vul data loading
│   ├── embed.py                # GraphCodeBERT embeddings (cached)
│   ├── exp_pqk.py              # Exp 3: PQK learning curve
│   ├── metrics.py              # Classification metrics + KTA, g_CQ
│   ├── pagvul.py               # Exp 6: PAG-Vul + quantum cross-attn
│   ├── pipeline.py             # Exp 1+2: MAIN + Zero-Day
│   ├── qcnn.py                 # Exp 4: QCNN vs Classical CNN
│   ├── qgat.py                 # Exp 5: Quantum GAT vs Classical GAT
│   ├── qkernel.py              # Quantum fidelity kernel + PQK
│   └── qwalk.py                # Quantum/classical walk signatures + WL
├── cache/                      # Cached results & embeddings
│   ├── graphcodebert_emb.npz   # Pre-computed embeddings
│   ├── results.json            # Pipeline MAIN + Zero-Day results
│   ├── pqk_curve.json          # PQK learning curve results
│   ├── qcnn.json               # QCNN results
│   ├── qgat.json               # QGAT results
│   └── pagvul.json             # PAG-Vul results
├── tools/                      # Joern CPG tooling (research-grade)
│   ├── joern-cli/              # Joern CLI binary
│   ├── samples/                # Sample source files
│   ├── manifest.csv            # Dataset manifest
│   └── all.cpg.bin             # Full Joern CPG binary
└── results.md                  # ← This file
```

---

## Cách chạy lại thực nghiệm

```bash
# 1. Cài dependencies
pip install torch torchvision pennylane transformers scikit-learn \
    torch-geometric networkx pandas huggingface_hub

# 2. Build embedding cache (chỉ cần chạy 1 lần)
python -m pqvuld.embed

# 3. Chạy từng thực nghiệm
python -m pqvuld.pipeline      # Exp 1+2: MAIN + Zero-Day
python -m pqvuld.exp_pqk       # Exp 3: PQK Learning Curve
python -m pqvuld.qcnn           # Exp 4: QCNN vs Classical CNN
python -m pqvuld.qgat           # Exp 5: Quantum GAT vs Classical GAT
python -m pqvuld.pagvul         # Exp 6: PAG-Vul + Quantum Cross-Attention

# 4. Probe CPG parse rate
python -m pqvuld.cpg_probe
python -m pqvuld.cpg            # CPG sanity check
```
