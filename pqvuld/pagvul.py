"""PAG-Vul (Prototype-Aware GAT) + quantum cross-attention experiment.

Faithful-lean implementation of the user's diagram:
  CPG -> GAT encoder -> global pool -> query q
  Prototype memory bank M (per-CWE centroids of training queries, pre-computed)
  Prototype cross-attention -> retrieved r -> classifier head([q; r])

Quantum insertion = the cross-attention SIMILARITY (the natural 'kernel' slot):
  classical  A = softmax(QK^T / sqrt(d))            (learnable Wq,Wk,Wv)
  quantum    A = softmax(QuantumKernel(q, M) / tau)  (fidelity or projected)

Encoder is shared & frozen across variants so the comparison isolates the
attention mechanism. Reports a metrics table: q-only / classical / quantum.
"""
from __future__ import annotations
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

from . import data as D
from . import embed as E  # noqa: F401  (kept for parity; unused here)
from . import cpg as CPG
from . import qkernel as QK
from . import metrics as M
from .pipeline import _primary_cwe

warnings.filterwarnings("ignore")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)

D_EMB, HID, HEADS, NLAYER, D_Q = 32, 64, 4, 2, 128
N_QUBITS = 8
TRAIN_N, VAL_N, TEST_N = 1400, 300, 500


# --------------------------------------------------------------------------- #
# CPG -> PyG graph
# --------------------------------------------------------------------------- #
def to_pyg(code, vocab):
    try:
        g = CPG.build_cpg(code)
    except Exception:  # noqa: BLE001
        return None
    nodes = list(g.nodes())
    if len(nodes) < 2:
        return None
    idx = {n: i for i, n in enumerate(nodes)}
    x = torch.tensor([vocab.get(str(g.nodes[n].get("label", "?")), 0)
                      for n in nodes], dtype=torch.long)
    e = [[idx[u], idx[v]] for u, v in g.edges()]
    e += [[b, a] for a, b in e]                       # undirected
    if not e:
        return None
    edge_index = torch.tensor(e, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)


def build_vocab(codes):
    vocab = {}
    for c in codes:
        try:
            g = CPG.build_cpg(c)
        except Exception:  # noqa: BLE001
            continue
        for n in g.nodes():
            lab = str(g.nodes[n].get("label", "?"))
            vocab.setdefault(lab, len(vocab) + 1)
    return vocab


def make_split(df, split, n, seed, vocab):
    sub = df[df.split == split]
    rng = np.random.default_rng(seed)
    pos = rng.choice(sub[sub.label == 1].index, n // 2, replace=False)
    neg = rng.choice(sub[sub.label == 0].index, n - len(pos), replace=False)
    idx = np.concatenate([pos, neg]); rng.shuffle(idx)
    rows = df.loc[idx]
    data, y, cwe = [], [], []
    for _, r in rows.iterrows():
        d = to_pyg(r["code"], vocab)
        if d is None:
            continue
        d.y = torch.tensor([int(r["label"])])
        data.append(d); y.append(int(r["label"]))
        cwe.append(_primary_cwe(r["cwe"]))
    return data, np.array(y), np.array(cwe, dtype=object)


# --------------------------------------------------------------------------- #
# GAT encoder
# --------------------------------------------------------------------------- #
class GATEncoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, D_EMB)
        self.g1 = GATConv(D_EMB, HID, heads=HEADS, concat=True)
        self.g2 = GATConv(HID * HEADS, D_Q, heads=1, concat=True)

    def forward(self, batch):
        h = self.emb(batch.x)
        h = F.elu(self.g1(h, batch.edge_index))
        h = F.elu(self.g2(h, batch.edge_index))
        return global_mean_pool(h, batch.batch)        # (B, D_Q)


class _Head(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 64), nn.ReLU(),
                                 nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


def train_encoder(train_data, ytr, val_data, yva, vocab, epochs=40):
    enc = GATEncoder(len(vocab)).to(DEV)
    head = _Head(D_Q).to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()),
                           lr=1e-3, weight_decay=1e-4)
    w = torch.tensor([1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum()))],
                     device=DEV)
    loader = DataLoader(train_data, batch_size=64, shuffle=True)
    best, best_state = -1, None
    for ep in range(epochs):
        enc.train(); head.train()
        for b in loader:
            b = b.to(DEV); opt.zero_grad()
            out = head(enc(b))
            loss = F.cross_entropy(out, b.y.view(-1), weight=w)
            loss.backward(); opt.step()
        f1 = _enc_val_f1(enc, head, val_data, yva)
        if f1 > best:
            best = f1
            best_state = ({k: v.clone() for k, v in enc.state_dict().items()})
    enc.load_state_dict(best_state)
    enc.eval()
    print(f"  encoder trained, best val F1(q-only head)={best:.3f}", flush=True)
    return enc


@torch.no_grad()
def _enc_val_f1(enc, head, data, y):
    q = embed_queries(enc, data)
    pred = head(torch.tensor(q, device=DEV)).argmax(1).cpu().numpy()
    from sklearn.metrics import f1_score
    return f1_score(y, pred, zero_division=0)


@torch.no_grad()
def embed_queries(enc, data):
    loader = DataLoader(data, batch_size=128)
    out = [enc(b.to(DEV)).cpu().numpy() for b in loader]
    return np.concatenate(out, 0)


# --------------------------------------------------------------------------- #
# prototype memory bank
# --------------------------------------------------------------------------- #
def build_prototypes(q, y, cwe, per_cwe=3, top_cwe=6, normal_k=4):
    protos = []
    vuln = (y == 1)
    cwes = [c for c in cwe[vuln] if c]
    import collections
    common = [c for c, _ in collections.Counter(cwes).most_common(top_cwe)]
    for c in common:
        mask = vuln & np.array([x == c for x in cwe])
        if mask.sum() >= per_cwe:
            km = KMeans(per_cwe, n_init=3, random_state=0).fit(q[mask])
            protos.append(km.cluster_centers_)
    if (y == 0).sum() >= normal_k:
        km = KMeans(normal_k, n_init=3, random_state=0).fit(q[y == 0])
        protos.append(km.cluster_centers_)
    return np.concatenate(protos, 0).astype(np.float32)    # (m, D_Q)


# --------------------------------------------------------------------------- #
# attention heads (classical + quantum), trained on frozen q
# --------------------------------------------------------------------------- #
class ClassicalPAG(nn.Module):
    def __init__(self, m, dk=64, dv=64):
        super().__init__()
        self.Wq = nn.Linear(D_Q, dk); self.Wk = nn.Linear(D_Q, dk)
        self.Wv = nn.Linear(D_Q, dv)
        self.head = _Head(D_Q + dv); self.dk = dk

    def forward(self, q, Mt):
        Q = self.Wq(q); K = self.Wk(Mt); V = self.Wv(Mt)
        A = torch.softmax(Q @ K.t() / (self.dk ** 0.5), dim=1)
        return self.head(torch.cat([q, A @ V], dim=1))


class QuantumPAG(nn.Module):
    """Attention scores come from a fixed quantum kernel (precomputed)."""
    def __init__(self, m, dv=64):
        super().__init__()
        self.Wv = nn.Linear(D_Q, dv)
        self.head = _Head(D_Q + dv)
        self.tau = nn.Parameter(torch.tensor(0.1))

    def forward(self, q, Mt, qk_scores):
        A = torch.softmax(qk_scores / self.tau.clamp(min=1e-3), dim=1)
        return self.head(torch.cat([q, A @ self.Wv(Mt)], dim=1))


def train_head(model, q, y, qva, yva, Mt, scores=None, scores_va=None,
               epochs=120):
    q = torch.tensor(q, device=DEV); qva_t = torch.tensor(qva, device=DEV)
    yt = torch.tensor(y, device=DEV)
    w = torch.tensor([1.0, float((y == 0).sum() / max(1, (y == 1).sum()))],
                     device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    from sklearn.metrics import f1_score
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out = model(q, Mt, scores) if scores is not None else model(q, Mt)
        loss = F.cross_entropy(out, yt, weight=w)
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            o = (model(qva_t, Mt, scores_va) if scores_va is not None
                 else model(qva_t, Mt))
            f1 = f1_score(yva, o.argmax(1).cpu().numpy(), zero_division=0)
        if f1 > best:
            best = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def eval_head(model, q, y, Mt, scores=None):
    qt = torch.tensor(q, device=DEV)
    o = model(qt, Mt, scores) if scores is not None else model(qt, Mt)
    s = torch.softmax(o, 1)[:, 1].cpu().numpy()
    return M.classification_metrics(y, (s > 0.5).astype(int), s)


# --------------------------------------------------------------------------- #
# quantum kernel scores between queries and prototypes
# --------------------------------------------------------------------------- #
def quantum_scores(qk, q, Mproto, scaler, pca, kind="fidelity"):
    def ang(X):
        return np.pi / (1.0 + np.exp(-pca.transform(scaler.transform(X))))
    Sq = qk.statevectors(ang(q))
    Sm = qk.statevectors(ang(Mproto))
    if kind == "fidelity":
        return np.abs(Sq @ Sm.conj().T) ** 2               # (N, m)
    Bq = QK.bloch_features(Sq, N_QUBITS)
    Bm = QK.bloch_features(Sm, N_QUBITS)
    from sklearn.metrics.pairwise import rbf_kernel
    return rbf_kernel(Bq, Bm, gamma=1.0 / Bq.shape[1])


def run():
    df = D.load()
    print("building vocab + graphs ...", flush=True)
    seed_rows = df[df.split == "train"].sample(2000, random_state=0)
    vocab = build_vocab(seed_rows["code"].tolist())
    print(f"  vocab size = {len(vocab)}", flush=True)
    tr_d, ytr, ctr = make_split(df, "train", TRAIN_N, 1, vocab)
    va_d, yva, cva = make_split(df, "train", VAL_N, 2, vocab)
    te_d, yte, cte = make_split(df, "test", TEST_N, 3, vocab)
    print(f"  graphs: train={len(ytr)} val={len(yva)} test={len(yte)}",
          flush=True)

    enc = train_encoder(tr_d, ytr, va_d, yva, vocab)
    qtr = embed_queries(enc, tr_d)
    qva = embed_queries(enc, va_d)
    qte = embed_queries(enc, te_d)

    Mproto = build_prototypes(qtr, ytr, ctr)
    Mt = torch.tensor(Mproto, device=DEV)
    print(f"  prototypes m = {Mproto.shape[0]}", flush=True)

    res = {}
    # q-only baseline head
    h0 = _Head(D_Q).to(DEV)
    h0 = _train_qonly(h0, qtr, ytr, qva, yva)
    res["q-only (GAT)"] = _eval_qonly(h0, qte, yte)

    # classical PAG-Vul
    cm = ClassicalPAG(Mproto.shape[0]).to(DEV)
    cm = train_head(cm, qtr, ytr, qva, yva, Mt)
    res["Classical PAG-Vul"] = eval_head(cm, qte, yte, Mt)

    # quantum cross-attention (fidelity + projected)
    qk = QK.QuantumKernel(n_qubits=N_QUBITS, reps=2)
    sc = StandardScaler().fit(qtr)
    pca = PCA(N_QUBITS, random_state=0).fit(sc.transform(qtr))
    for kind in ("fidelity", "projected"):
        s_tr = torch.tensor(quantum_scores(qk, qtr, Mproto, sc, pca, kind),
                            dtype=torch.float32, device=DEV)
        s_va = torch.tensor(quantum_scores(qk, qva, Mproto, sc, pca, kind),
                            dtype=torch.float32, device=DEV)
        s_te = torch.tensor(quantum_scores(qk, qte, Mproto, sc, pca, kind),
                            dtype=torch.float32, device=DEV)
        qm = QuantumPAG(Mproto.shape[0]).to(DEV)
        qm = train_head(qm, qtr, ytr, qva, yva, Mt, s_tr, s_va)
        res[f"Quantum PAG-Vul ({kind})"] = eval_head(qm, qte, yte, Mt, s_te)
    return res, (len(ytr), len(yva), len(yte))


def _train_qonly(head, qtr, ytr, qva, yva, epochs=120):
    q = torch.tensor(qtr, device=DEV); yt = torch.tensor(ytr, device=DEV)
    w = torch.tensor([1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum()))],
                     device=DEV)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    from sklearn.metrics import f1_score
    best, st = -1, None
    for _ in range(epochs):
        head.train(); opt.zero_grad()
        loss = F.cross_entropy(head(q), yt, weight=w); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            f1 = f1_score(yva, head(torch.tensor(qva, device=DEV)).argmax(1)
                          .cpu().numpy(), zero_division=0)
        if f1 > best:
            best, st = f1, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(st)
    return head


@torch.no_grad()
def _eval_qonly(head, qte, yte):
    s = torch.softmax(head(torch.tensor(qte, device=DEV)), 1)[:, 1].cpu().numpy()
    return M.classification_metrics(yte, (s > 0.5).astype(int), s)


def _fmt(res):
    cols = ["ACC", "BAL_ACC", "PREC", "REC", "F1", "MCC", "AUROC", "AUPR"]
    head = f"{'MODEL':<28}" + "".join(f"{c:>8}" for c in cols)
    print(head); print("-" * len(head))
    for name, m in res.items():
        print(f"{name:<28}" + "".join(f"{m[c]:>8.3f}" for c in cols))


if __name__ == "__main__":
    res, sizes = run()
    print(f"\n===== PAG-Vul +/- quantum cross-attention (test, "
          f"sizes={sizes}) =====")
    _fmt(res)
    import json, os
    p = os.path.join(os.path.dirname(__file__), "..", "cache", "pagvul.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("\nsaved", p)
