"""Graph -> fixed-length signatures.

CTQW (quantum walk) signature  vs  classical heat-diffusion (random walk)
signature, computed from the SAME graph Hamiltonian, so the only difference is
quantum interference -> a clean ablation isolating the 'quantum' factor.

Also a Weisfeiler-Lehman subtree-histogram feature map = the classical 1-WL
reference that G1 claims the quantum walk can exceed.

Encoding stage 1 of the pipeline: CPG -> H = A + diag(node-type potential).
"""
from __future__ import annotations
import hashlib
from collections import Counter
import numpy as np
import networkx as nx

MAX_NODES = 400          # cap eigh cost; large graphs are truncated
TIMES = np.linspace(0.2, 4.0, 8)
PCTS = (10, 25, 50, 75, 90)


def _pot(label: str) -> float:
    h = int(hashlib.md5(label.encode("utf-8")).hexdigest(), 16)
    return (h % 997) / 997.0


def build_H(g: nx.Graph) -> tuple[np.ndarray, list]:
    nodes = list(g.nodes())[:MAX_NODES]
    idx = {n: i for i, n in enumerate(nodes)}
    k = len(nodes)
    H = np.zeros((k, k), dtype=np.float64)
    for u, v in g.edges():
        if u in idx and v in idx:
            i, j = idx[u], idx[v]
            H[i, j] = 1.0
            H[j, i] = 1.0
    for n in nodes:
        i = idx[n]
        H[i, i] = _pot(str(g.nodes[n].get("label", "?")))
    return H, nodes


def walk_signature(g: nx.Graph, kind: str = "quantum") -> np.ndarray | None:
    H, nodes = build_H(g)
    k = H.shape[0]
    if k == 0:
        return None
    w, V = np.linalg.eigh(H)
    V2 = V ** 2                                   # u_{vk}^2  (k, k), real
    feats: list[float] = []
    wshift = w - w.min()
    for t in TIMES:
        if kind == "quantum":
            amp = V2 @ np.exp(-1j * w * t)        # CTQW return amplitude / node
            val = np.abs(amp) ** 2
        else:                                      # classical heat diffusion
            val = V2 @ np.exp(-wshift * t)
        feats.append(val.mean())
        feats.append(val.std())
        feats.extend(np.percentile(val, PCTS))
    feats.append(k)                                # graph size
    return np.asarray(feats, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Weisfeiler-Lehman subtree-histogram features (classical 1-WL reference)
# --------------------------------------------------------------------------- #
def wl_features(g: nx.Graph, h_iter: int = 3) -> Counter:
    labels = {n: str(g.nodes[n].get("label", "?")) for n in g.nodes()}
    feat: Counter = Counter(labels.values())
    adj = {n: list(g.neighbors(n)) for n in g.nodes()}
    for _ in range(h_iter):
        new = {}
        for n in g.nodes():
            sig = labels[n] + "|" + ",".join(sorted(labels[m] for m in adj[n]))
            new[n] = hashlib.md5(sig.encode()).hexdigest()[:8]
        labels = new
        feat.update(labels.values())
    return feat


def wl_kernel_matrix(feats_a: list[Counter],
                     feats_b: list[Counter] | None = None) -> np.ndarray:
    feats_b = feats_a if feats_b is None else feats_b
    vocab = sorted({k for f in (feats_a + feats_b) for k in f})
    vi = {k: i for i, k in enumerate(vocab)}

    def mat(fs):
        M = np.zeros((len(fs), len(vocab)))
        for r, f in enumerate(fs):
            for k, c in f.items():
                M[r, vi[k]] = c
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return M / n
    A, B = mat(feats_a), mat(feats_b)
    return A @ B.T
