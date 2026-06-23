"""Standard classification metrics + quantum-kernel diagnostics."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score,
                             average_precision_score)


def fpr_at_tpr(y_true, y_score, tpr_target=0.95) -> float:
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(pos, 1 - tpr_target)        # threshold giving ~tpr
    return float((neg >= thr).mean())


def classification_metrics(y_true, y_pred, y_score) -> dict:
    y_true = np.asarray(y_true)
    out = {
        "ACC": accuracy_score(y_true, y_pred),
        "BAL_ACC": balanced_accuracy_score(y_true, y_pred),
        "PREC": precision_score(y_true, y_pred, zero_division=0),
        "REC": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    try:
        out["AUROC"] = roc_auc_score(y_true, y_score)
        out["AUPR"] = average_precision_score(y_true, y_score)
        out["FPR@95"] = fpr_at_tpr(y_true, y_score, 0.95)
    except Exception:  # noqa: BLE001
        out["AUROC"] = out["AUPR"] = out["FPR@95"] = float("nan")
    return out


# --------------------------------------------------------------------------- #
# quantum-kernel diagnostics
# --------------------------------------------------------------------------- #
def kernel_target_alignment(K: np.ndarray, y: np.ndarray) -> float:
    """Centered KTA in [-1,1]: how well kernel geometry matches the labels."""
    y = np.where(np.asarray(y) > 0, 1.0, -1.0)
    Y = np.outer(y, y)
    n = K.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    Kc = J @ K @ J
    num = float((Kc * Y).sum())
    den = float(np.linalg.norm(Kc) * np.linalg.norm(Y))
    return num / den if den else float("nan")


def geometric_difference(K_classical: np.ndarray, K_quantum: np.ndarray,
                         reg: float = 1e-6) -> float:
    """g_CQ (Huang et al., Nature Comm 2021). Large -> the quantum kernel sees
    structure the classical kernel cannot reproduce (potential advantage).

      g = sqrt( || sqrt(Kq) Kc^{-1} sqrt(Kq) ||_inf ),  kernels trace-normalized.
    """
    n = K_classical.shape[0]
    Kc = K_classical * (n / np.trace(K_classical))
    Kq = K_quantum * (n / np.trace(K_quantum))
    Kc = Kc + reg * np.eye(n)
    wq, Vq = np.linalg.eigh(Kq)
    wq = np.clip(wq, 0, None)
    sqrt_Kq = (Vq * np.sqrt(wq)) @ Vq.T
    Kc_inv = np.linalg.inv(Kc)
    M = sqrt_Kq @ Kc_inv @ sqrt_Kq
    return float(np.sqrt(np.linalg.norm(M, 2)))
