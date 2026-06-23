"""Experiment #1: Projected Quantum Kernel on GraphCodeBERT embeddings,
few-shot learning curve vs classical RBF. No GAT, no graph -- pure G2
(data-efficiency) route. Tests the only regime where quantum kernels can win.

Models (all SVC, fixed C=1 / gamma='scale' for a fair, tuning-free compare):
  PQK         : RBF on per-qubit Bloch features (projected quantum kernel)
  Fidelity-QK : precomputed |<phi|phi>|^2 quantum kernel
  RBF-full    : classical RBF on full 768-d GraphCodeBERT emb (the real baseline)
  RBF-pca8    : classical RBF on the same PCA-8 input the quantum models see
Curve over n_train in {20,50,100,300,500}, 5 seeds each, fixed test set.
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, average_precision_score

from . import data as D
from . import embed as E
from . import qkernel as QK

warnings.filterwarnings("ignore")
N_QUBITS = 8
NS = [20, 50, 100, 300, 500]
SEEDS = range(5)
TEST_N = 300
RESULTS = os.path.join(os.path.dirname(__file__), "..", "cache",
                       "pqk_curve.json")


def _balanced(df, split, n, seed):
    sub = df[df.split == split]
    rng = np.random.default_rng(seed)
    pos = rng.choice(sub[sub.label == 1].index, n // 2, replace=False)
    neg = rng.choice(sub[sub.label == 0].index, n - len(pos), replace=False)
    idx = np.concatenate([pos, neg])
    rng.shuffle(idx)
    return df.loc[idx]


def _angles(Xtr, Xte, fit_dim):
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=fit_dim, random_state=0).fit(sc.transform(Xtr))
    f = lambda X: np.pi / (1.0 + np.exp(-pca.transform(sc.transform(X))))
    return f(Xtr), f(Xte)


def _f1_aupr(y, pred, score):
    return (f1_score(y, pred, zero_division=0),
            average_precision_score(y, score))


def run():
    df = D.load()
    qk = QK.QuantumKernel(n_qubits=N_QUBITS, reps=2)

    # fixed test set
    te = _balanced(df, "test", TEST_N, 999)
    Xte_full = E.get_matrix(te["code"].tolist())
    yte = te["label"].to_numpy()

    out = {m: {n: {"F1": [], "AUPR": []} for n in NS}
           for m in ["PQK", "Fidelity-QK", "RBF-full", "RBF-pca8"]}

    for n in NS:
        for seed in SEEDS:
            tr = _balanced(df, "train", n, seed)
            Xtr_full = E.get_matrix(tr["code"].tolist())
            ytr = tr["label"].to_numpy()

            # ----- quantum representations (PCA-8 -> angles -> states) -----
            atr, ate = _angles(Xtr_full, Xte_full, N_QUBITS)
            Str, Ste = qk.statevectors(atr), qk.statevectors(ate)

            # PQK: RBF on Bloch features
            Btr = QK.bloch_features(Str, N_QUBITS)
            Bte = QK.bloch_features(Ste, N_QUBITS)
            scb = StandardScaler().fit(Btr)
            m = SVC(C=1, gamma="scale").fit(scb.transform(Btr), ytr)
            s = m.decision_function(scb.transform(Bte))
            f1, ap = _f1_aupr(yte, (s > 0).astype(int), s)
            out["PQK"][n]["F1"].append(f1); out["PQK"][n]["AUPR"].append(ap)

            # Fidelity quantum kernel (precomputed)
            Ktr = np.abs(Str @ Str.conj().T) ** 2
            Kte = np.abs(Ste @ Str.conj().T) ** 2
            m = SVC(C=1, kernel="precomputed").fit(Ktr, ytr)
            s = m.decision_function(Kte)
            f1, ap = _f1_aupr(yte, (s > 0).astype(int), s)
            out["Fidelity-QK"][n]["F1"].append(f1)
            out["Fidelity-QK"][n]["AUPR"].append(ap)

            # classical RBF on full 768-d emb (real baseline)
            sc = StandardScaler().fit(Xtr_full)
            m = SVC(C=1, gamma="scale").fit(sc.transform(Xtr_full), ytr)
            s = m.decision_function(sc.transform(Xte_full))
            f1, ap = _f1_aupr(yte, (s > 0).astype(int), s)
            out["RBF-full"][n]["F1"].append(f1)
            out["RBF-full"][n]["AUPR"].append(ap)

            # classical RBF on PCA-8 (same input as quantum)
            sc2 = StandardScaler().fit(atr)
            m = SVC(C=1, gamma="scale").fit(sc2.transform(atr), ytr)
            s = m.decision_function(sc2.transform(ate))
            f1, ap = _f1_aupr(yte, (s > 0).astype(int), s)
            out["RBF-pca8"][n]["F1"].append(f1)
            out["RBF-pca8"][n]["AUPR"].append(ap)
        print(f"n={n:4d} done", flush=True)

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2, default=float)

    # tables
    for metric in ("F1", "AUPR"):
        print(f"\n===== {metric} (mean +/- std over {len(list(SEEDS))} "
              f"seeds), test n={TEST_N} =====")
        head = f"{'n_train':>8}" + "".join(
            f"{m:>18}" for m in out)
        print(head)
        for n in NS:
            row = f"{n:>8}"
            for m in out:
                v = np.array(out[m][n][metric])
                row += f"{v.mean():>10.3f}+-{v.std():<5.3f}"
            print(row)
    print("\nsaved", RESULTS)


if __name__ == "__main__":
    run()
