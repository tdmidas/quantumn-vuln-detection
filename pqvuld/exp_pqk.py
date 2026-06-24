"""Experiment: Projected Quantum Kernel on GraphCodeBERT embeddings vs classical
RBF, on the FULL 70/15/15 split (no few-shot curve).

Models (all SVC, fixed C=1 / gamma='scale' for a fair, tuning-free compare):
  PQK         : RBF on per-qubit Bloch features (projected quantum kernel)
  Fidelity-QK : precomputed |<phi|phi>|^2 quantum kernel
  RBF-full    : classical RBF on full 768-d GraphCodeBERT emb (the real baseline)
  RBF-pca8    : classical RBF on the same PCA-8 input the quantum models see

Train on the full train fold, evaluate on the full test fold. The fidelity
kernel is O(N^2): its Gram matrix and precomputed SVM on ~12k samples are heavy.
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import data as D
from . import embed as E
from . import qkernel as QK
from . import metrics as M

warnings.filterwarnings("ignore")
N_QUBITS = 8
SPLIT_SEED = 0
RESULTS = os.path.join(os.path.dirname(__file__), "..", "cache", "pqk.json")


def _angles(Xtr, Xte, fit_dim):
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=fit_dim, random_state=0).fit(sc.transform(Xtr))
    f = lambda X: np.pi / (1.0 + np.exp(-pca.transform(sc.transform(X))))
    return f(Xtr), f(Xte)


def run():
    df = D.load()
    df = D.split_3way(df, seed=SPLIT_SEED)
    qk = QK.QuantumKernel(n_qubits=N_QUBITS, reps=2)

    tr = df[df.fold == "train"]
    te = df[df.fold == "test"]
    Xtr_full = E.get_matrix(tr["code"].tolist())
    ytr = tr["label"].to_numpy()
    Xte_full = E.get_matrix(te["code"].tolist())
    yte = te["label"].to_numpy()
    print(f"train={len(ytr)} test={len(yte)} (full 70/15/15)", flush=True)

    # quantum representations: PCA-8 -> angles -> statevectors
    atr, ate = _angles(Xtr_full, Xte_full, N_QUBITS)
    Str, Ste = qk.statevectors(atr), qk.statevectors(ate)
    print("statevectors done", flush=True)

    res = {}

    # PQK: RBF on Bloch features
    Btr = QK.bloch_features(Str, N_QUBITS)
    Bte = QK.bloch_features(Ste, N_QUBITS)
    scb = StandardScaler().fit(Btr)
    m = SVC(C=1, gamma="scale").fit(scb.transform(Btr), ytr)
    s = m.decision_function(scb.transform(Bte))
    res["PQK"] = M.classification_metrics(yte, (s > 0).astype(int), s)
    print("PQK done", flush=True)

    # Fidelity quantum kernel (precomputed, O(N^2))
    Ktr = np.abs(Str @ Str.conj().T) ** 2
    Kte = np.abs(Ste @ Str.conj().T) ** 2
    m = SVC(C=1, kernel="precomputed").fit(Ktr, ytr)
    s = m.decision_function(Kte)
    res["Fidelity-QK"] = M.classification_metrics(yte, (s > 0).astype(int), s)
    print("Fidelity-QK done", flush=True)

    # classical RBF on full 768-d emb (real baseline)
    sc = StandardScaler().fit(Xtr_full)
    m = SVC(C=1, gamma="scale").fit(sc.transform(Xtr_full), ytr)
    s = m.decision_function(sc.transform(Xte_full))
    res["RBF-full"] = M.classification_metrics(yte, (s > 0).astype(int), s)

    # classical RBF on PCA-8 (same input as quantum)
    sc2 = StandardScaler().fit(atr)
    m = SVC(C=1, gamma="scale").fit(sc2.transform(atr), ytr)
    s = m.decision_function(sc2.transform(ate))
    res["RBF-pca8"] = M.classification_metrics(yte, (s > 0).astype(int), s)
    print("RBF baselines done", flush=True)

    return res, (len(ytr), len(yte))


def _fmt(res):
    cols = ["ACC", "BAL_ACC", "PREC", "REC", "F1", "MCC", "AUROC", "AUPR"]
    head = f"{'MODEL':<14}" + "".join(f"{c:>9}" for c in cols)
    print(head); print("-" * len(head))
    for name, m in res.items():
        print(f"{name:<14}" + "".join(f"{m[c]:>9.3f}" for c in cols))


if __name__ == "__main__":
    res, sizes = run()
    print(f"\n===== PQK vs classical (full 70/15/15, "
          f"train/test={sizes}) =====")
    _fmt(res)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump({"res": res, "sizes": sizes}, f, indent=2, default=float)
    print("\nsaved", RESULTS)
