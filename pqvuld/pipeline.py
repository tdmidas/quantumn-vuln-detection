"""End-to-end pipeline: CPG -> quantum-walk kernel -> SVM, 6 models, 3 protocols.

Protocols
  MAIN     : train/val/test classification, full metric table for all models
  ZERO-DAY : leave-one-CWE-out (detect an unseen vulnerability class)
  (G2 few-shot diagnostics g_CQ / KTA are reported inside MAIN)

Quantum methods run in the few-shot regime (quantum kernel is O(N^2)); the
representation is the pure-Python CPG (validated) so the loop has no JVM
dependency. Joern's all.cpg.bin is kept on disk as the research-grade variant.
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score

from . import data as D
from . import embed as E
from . import joern_cpg as JCPG
from . import qwalk as QW
from . import qkernel as QK
from . import metrics as M

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(0)
N_QUBITS = 8
SPLIT_SEED = 0
RESULTS = os.path.join(os.path.dirname(__file__), "..", "cache", "results.json")


# --------------------------------------------------------------------------- #
# feature building
# --------------------------------------------------------------------------- #
def build_features(rows):
    """Return dict of per-sample features; drop rows whose CPG fails."""
    qsig, cwsig, wlf, codes, labels, keep = [], [], [], [], [], []
    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="build_features",
                     leave=False, mininterval=5):
        g = JCPG.get(int(r["uid"]))      # real Joern CPG (AST+CFG) for this uid
        if g is None:
            continue
        sq = QW.walk_signature(g, "quantum")
        sc = QW.walk_signature(g, "classical")
        if sq is None or sc is None or not np.all(np.isfinite(sq)):
            continue
        qsig.append(sq)
        cwsig.append(sc)
        wlf.append(QW.wl_features(g))
        codes.append(r["code"])
        labels.append(int(r["label"]))
        keep.append(r["uid"])
    emb = E.get_matrix(codes)
    return {
        "qsig": np.array(qsig), "cwsig": np.array(cwsig), "wl": wlf,
        "emb": emb, "y": np.array(labels), "uid": np.array(keep),
    }


def to_angles(train, *others):
    sc = StandardScaler().fit(train)
    pca = PCA(n_components=N_QUBITS, random_state=0).fit(sc.transform(train))

    def tf(X):
        z = pca.transform(sc.transform(X))
        return np.pi / (1.0 + np.exp(-z))          # -> (0, pi) angles
    return tf(train), [tf(o) for o in others]


# --------------------------------------------------------------------------- #
# model fit/eval helpers
# --------------------------------------------------------------------------- #
def _eval_precomputed(Ktr, ytr, Kva, yva, Kte, yte, Cgrid=(0.1, 1, 10, 100)):
    best = None
    for C in Cgrid:
        m = SVC(C=C, kernel="precomputed")
        m.fit(Ktr, ytr)
        s = m.decision_function(Kva)
        f1 = f1_score(yva, (s > 0).astype(int), zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, m)
    m = best[1]
    s = m.decision_function(Kte)
    return M.classification_metrics(yte, (s > 0).astype(int), s)


def _eval_rbf(Xtr, ytr, Xva, yva, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for C in (0.1, 1, 10, 100):
        for g in ("scale", 0.01, 0.1):
            m = SVC(C=C, gamma=g, kernel="rbf")
            m.fit(Xtr, ytr)
            s = m.decision_function(Xva)
            f1 = f1_score(yva, (s > 0).astype(int), zero_division=0)
            if best is None or f1 > best[0]:
                best = (f1, m)
    m = best[1]
    s = m.decision_function(Xte)
    return M.classification_metrics(yte, (s > 0).astype(int), s)


# --------------------------------------------------------------------------- #
# MAIN protocol
# --------------------------------------------------------------------------- #
def run_main():
    df = D.load()
    df = D.split_3way(df, seed=SPLIT_SEED)
    print("building features (full 70/15/15, train/val/test) ...", flush=True)
    tr = build_features(df[df.fold == "train"])
    va = build_features(df[df.fold == "val"])
    te = build_features(df[df.fold == "test"])
    print(f"  sizes: train={len(tr['y'])} val={len(va['y'])} "
          f"test={len(te['y'])}", flush=True)

    qk = QK.QuantumKernel(n_qubits=N_QUBITS, reps=2)

    # quantum-walk angles + classical-walk angles
    aq_tr, (aq_va, aq_te) = to_angles(tr["qsig"], va["qsig"], te["qsig"])
    ac_tr, (ac_va, ac_te) = to_angles(tr["cwsig"], va["cwsig"], te["cwsig"])

    # precompute statevectors once per representation
    print("computing statevectors (quantum + classical walk) ...", flush=True)
    Sq = {k: qk.statevectors(v) for k, v in
          {"tr": aq_tr, "va": aq_va, "te": aq_te}.items()}
    Sc = {k: qk.statevectors(v) for k, v in
          {"tr": ac_tr, "va": ac_va, "te": ac_te}.items()}

    def qgram(S_rows, S_cols):
        return np.abs(S_rows @ S_cols.conj().T) ** 2

    res = {}
    # M1: quantum-walk + quantum kernel  (PROPOSED)
    print("[1/6] QWalk+QKernel (precomputed SVM, O(N^2)) ...", flush=True)
    res["QWalk+QKernel (proposed)"] = _eval_precomputed(
        qgram(Sq["tr"], Sq["tr"]), tr["y"], qgram(Sq["va"], Sq["tr"]), va["y"],
        qgram(Sq["te"], Sq["tr"]), te["y"])
    # M2: quantum-walk + RBF
    print("[2/6] QWalk + RBF ...", flush=True)
    res["QWalk + RBF"] = _eval_rbf(tr["qsig"], tr["y"], va["qsig"], va["y"],
                                   te["qsig"], te["y"])
    # M3: classical-walk + quantum kernel
    print("[3/6] ClassWalk + QKernel ...", flush=True)
    res["ClassWalk + QKernel"] = _eval_precomputed(
        qgram(Sc["tr"], Sc["tr"]), tr["y"], qgram(Sc["va"], Sc["tr"]), va["y"],
        qgram(Sc["te"], Sc["tr"]), te["y"])
    # M4: classical-walk + RBF
    print("[4/6] ClassWalk + RBF ...", flush=True)
    res["ClassWalk + RBF"] = _eval_rbf(tr["cwsig"], tr["y"], va["cwsig"],
                                       va["y"], te["cwsig"], te["y"])
    # M5: WL kernel (1-WL reference)
    print("[5/6] WL-kernel ...", flush=True)
    res["WL-kernel (1-WL ref)"] = _eval_precomputed(
        QW.wl_kernel_matrix(tr["wl"]), tr["y"],
        QW.wl_kernel_matrix(va["wl"], tr["wl"]), va["y"],
        QW.wl_kernel_matrix(te["wl"], tr["wl"]), te["y"])
    # M6: GraphCodeBERT + RBF (vector baseline)
    print("[6/6] GraphCodeBERT + RBF ...", flush=True)
    res["GraphCodeBERT + RBF"] = _eval_rbf(tr["emb"], tr["y"], va["emb"],
                                           va["y"], te["emb"], te["y"])

    # diagnostics (G2): g_CQ(classical WL || quantum) and KTA on train
    Kq_tr = qgram(Sq["tr"], Sq["tr"])
    Kwl_tr = QW.wl_kernel_matrix(tr["wl"])
    diag = {
        "g_CQ(WL||QWalk)": M.geometric_difference(Kwl_tr, Kq_tr),
        "KTA_quantum": M.kernel_target_alignment(Kq_tr, tr["y"]),
        "KTA_WL": M.kernel_target_alignment(Kwl_tr, tr["y"]),
    }
    return res, diag, (len(tr["y"]), len(va["y"]), len(te["y"]))


# --------------------------------------------------------------------------- #
# ZERO-DAY protocol: leave-one-CWE-out
# --------------------------------------------------------------------------- #
def _primary_cwe(s):
    s = str(s)
    for tok in s.replace("[", " ").replace("]", " ").replace("'", " ").split():
        if tok.startswith("CWE-") and tok not in D.NOISY_CWE:
            return tok
    return None


def _slice(feat, uids):
    """Index precomputed features by a set of uids (preserving order)."""
    pos = {u: i for i, u in enumerate(feat["uid"])}
    idx = [pos[u] for u in uids if u in pos]
    return {"qsig": feat["qsig"][idx],
            "wl": [feat["wl"][i] for i in idx],
            "y": feat["y"][idx]}


def run_zeroday(top_k=4, neg_test_frac=0.2):
    """Leave-one-CWE-out on FULL data: train on all other-CWE vuln + 80% of
    normals, test on ALL held-out-CWE vuln + the held-out 20% of normals.
    Features (CPG quantum-walk + WL) are built ONCE over all rows, then sliced
    per CWE."""
    import pandas as pd
    df = D.load()
    df = df.copy()
    df["pcwe"] = df["cwe"].map(_primary_cwe)
    vuln = df[(df.label == 1) & df["pcwe"].notna()]
    cwes = list(vuln["pcwe"].value_counts().index[:top_k])
    print("zero-day held-out CWEs:", cwes, flush=True)

    # split normals once into train / test pools (disjoint, shared across CWEs)
    normals = df[df.label == 0]
    rng = np.random.default_rng(0)
    neg_test = set(rng.choice(normals["uid"].to_numpy(),
                              int(neg_test_frac * len(normals)), replace=False))
    neg_train_uids = [u for u in normals["uid"] if u not in neg_test]
    neg_test_uids = list(neg_test)

    # build features ONCE over every row used anywhere in the protocol
    used = pd.concat([vuln, normals])
    print(f"building zero-day features once over {len(used)} rows ...",
          flush=True)
    feat = build_features(used)
    print(f"  features built for {len(feat['y'])} rows", flush=True)

    qk = QK.QuantumKernel(n_qubits=N_QUBITS, reps=2)
    rows = {}
    for c in cwes:
        tr_pos = vuln[vuln.pcwe != c]["uid"].tolist()
        te_pos = vuln[vuln.pcwe == c]["uid"].tolist()
        if len(te_pos) < 15:
            continue
        tr = _slice(feat, tr_pos + neg_train_uids)
        te = _slice(feat, te_pos + neg_test_uids)
        if len(set(te["y"])) < 2:
            continue
        # proposed quantum-walk + quantum kernel
        aq_tr, (aq_te,) = to_angles(tr["qsig"], te["qsig"])
        Str, Ste = qk.statevectors(aq_tr), qk.statevectors(aq_te)
        Ktr = np.abs(Str @ Str.conj().T) ** 2
        Kte = np.abs(Ste @ Str.conj().T) ** 2
        m = SVC(C=10, kernel="precomputed").fit(Ktr, tr["y"])
        s = m.decision_function(Kte)
        mq = M.classification_metrics(te["y"], (s > 0).astype(int), s)
        # WL baseline
        Ktr2 = QW.wl_kernel_matrix(tr["wl"])
        Kte2 = QW.wl_kernel_matrix(te["wl"], tr["wl"])
        m2 = SVC(C=10, kernel="precomputed").fit(Ktr2, tr["y"])
        s2 = m2.decision_function(Kte2)
        mw = M.classification_metrics(te["y"], (s2 > 0).astype(int), s2)
        rows[c] = {"n_train": int(len(tr["y"])),
                   "n_test_pos": int((te["y"] == 1).sum()),
                   "QWalk_AUPR": mq["AUPR"], "QWalk_REC": mq["REC"],
                   "WL_AUPR": mw["AUPR"], "WL_REC": mw["REC"]}
        print(f"  {c}: n_train={len(tr['y'])} test_pos={int((te['y']==1).sum())}"
              f" | QWalk AUPR={mq['AUPR']:.3f} REC={mq['REC']:.3f} | "
              f"WL AUPR={mw['AUPR']:.3f} REC={mw['REC']:.3f}", flush=True)
    return rows


# --------------------------------------------------------------------------- #
def _fmt_table(res):
    cols = ["ACC", "BAL_ACC", "PREC", "REC", "F1", "MCC", "AUROC", "AUPR",
            "FPR@95"]
    head = f"{'MODEL':<28}" + "".join(f"{c:>8}" for c in cols)
    print(head)
    print("-" * len(head))
    for name, m in res.items():
        print(f"{name:<28}" + "".join(f"{m[c]:>8.3f}" for c in cols))


if __name__ == "__main__":
    res, diag, sizes = run_main()
    print("\n========== MAIN: train/val/test (test-set metrics) ==========")
    print(f"sizes train/val/test = {sizes}\n")
    _fmt_table(res)
    print("\nQuantum diagnostics (on train kernel):")
    for k, v in diag.items():
        print(f"  {k:20s} {v:.4f}")
    print("\n========== ZERO-DAY: leave-one-CWE-out ==========")
    zd = run_zeroday()
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump({"main": res, "diag": diag, "sizes": sizes, "zeroday": zd},
                  f, indent=2, default=float)
    print("\nsaved", RESULTS)
