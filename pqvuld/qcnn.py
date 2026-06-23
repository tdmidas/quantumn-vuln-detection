"""QCNN (Cong et al.) + self-attentive pooling -- reference impl of
Hussain et al., Sci. Reports 2024 (Java QCNN vuln detector), run on PyCode-Vul.

Faithful-lean reproduction of the paper's classifier path:
  GraphCodeBERT seq features -> self-attentive pooling -> RY angle encode (8q)
  -> Quantum Conv/Pool layers (MERA-style reduction 8->4->2->1) -> <Z> -> logit

Honest note: the paper reports 99.2% on SARD (synthetic Java). PyCode-Vul is
real-world Python -> expect much lower, and not directly comparable. We compare
QCNN against a classical MLP on the SAME features for a fair read.
"""
from __future__ import annotations
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
from sklearn.metrics import f1_score

from . import data as D
from . import embed as E
from . import metrics as M

warnings.filterwarnings("ignore")
N_Q = 8
DEV_Q = "cpu"
TRAIN_N, VAL_N, TEST_N = 1200, 300, 500
EPOCHS, SEEDS = 40, [0, 1, 2]

_dev = qml.device("default.qubit", wires=N_Q)


def _conv(p, a, b):
    qml.RY(p[0], a); qml.RY(p[1], b)
    qml.CNOT(wires=[a, b])
    qml.RY(p[2], b)


def _pool(p, src, dst):
    qml.CNOT(wires=[src, dst])
    qml.RY(p[0], dst)


@qml.qnode(_dev, interface="torch", diff_method="backprop")
def _qcnn(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_Q), rotation="Y")
    w = weights
    i = 0
    # conv1 (brickwork) on 8 qubits
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (3, 4), (5, 6)]:
        _conv(w[i:i + 3], a, b); i += 3
    # pool1 -> active [0,2,4,6]
    for s, dvar in [(1, 0), (3, 2), (5, 4), (7, 6)]:
        _pool(w[i:i + 1], s, dvar); i += 1
    # conv2 on [0,2,4,6]
    for a, b in [(0, 2), (4, 6), (2, 4)]:
        _conv(w[i:i + 3], a, b); i += 3
    # pool2 -> active [0,4]
    for s, dvar in [(2, 0), (6, 4)]:
        _pool(w[i:i + 1], s, dvar); i += 1
    # conv3 + pool3 -> qubit 0
    _conv(w[i:i + 3], 0, 4); i += 3
    _pool(w[i:i + 1], 4, 0); i += 1
    return qml.expval(qml.PauliZ(0))


_N_WEIGHTS = 7 * 3 + 4 + 3 * 3 + 2 + 3 + 1   # = 39


class QCNN(nn.Module):
    """Self-attentive pooling -> RY encode -> QCNN -> logit."""
    def __init__(self, d_in=768, n_tokens=16):
        super().__init__()
        self.n_tokens = n_tokens
        self.tok_dim = 128 // n_tokens * n_tokens  # ensure divisible
        self.proj = nn.Linear(d_in, 128)
        self.attn = nn.MultiheadAttention(128 // n_tokens, num_heads=2,
                                          batch_first=True)
        self.to_q = nn.Linear(128 // n_tokens, N_Q)
        self.drop = nn.Dropout(0.3)
        self.qlayer = qml.qnn.TorchLayer(_qcnn, {"weights": (_N_WEIGHTS,)})
        self.head = nn.Linear(1, 2)

    def forward(self, x):
        h = self.proj(x)                                  # (B,128)
        d = 128 // self.n_tokens
        h = h.view(-1, self.n_tokens, d)                  # (B,T,d) tokens
        a, _ = self.attn(h, h, h)                         # self-attention
        pooled = a.mean(dim=1)                            # attentive pool (B,d)
        ang = torch.tanh(self.to_q(self.drop(pooled))) * np.pi   # (B,N_Q)
        z = self.qlayer(ang).view(-1, 1).float()          # (B,1)
        return self.head(z)


class ClassicalCNN(nn.Module):
    """Same front-end (self-attn pooling), classical MLP head instead of QCNN."""
    def __init__(self, d_in=768, n_tokens=16):
        super().__init__()
        self.n_tokens = n_tokens
        self.proj = nn.Linear(d_in, 128)
        self.attn = nn.MultiheadAttention(128 // n_tokens, num_heads=2,
                                          batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(128 // n_tokens, 32), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(32, 2))

    def forward(self, x):
        h = self.proj(x).view(-1, self.n_tokens, 128 // self.n_tokens)
        a, _ = self.attn(h, h, h)
        return self.mlp(a.mean(dim=1))


def _balanced(df, split, n, seed):
    sub = df[df.split == split]
    rng = np.random.default_rng(seed)
    pos = rng.choice(sub[sub.label == 1].index, n // 2, replace=False)
    neg = rng.choice(sub[sub.label == 0].index, n - len(pos), replace=False)
    idx = np.concatenate([pos, neg]); rng.shuffle(idx)
    rows = df.loc[idx]
    return E.get_matrix(rows["code"].tolist()), rows["label"].to_numpy()


def train_eval(model, Xtr, ytr, Xva, yva, Xte, yte, dev):
    model = model.to(dev)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    ytr_t = torch.tensor(ytr, device=dev)
    w = torch.tensor([1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum()))],
                     device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    best, st = -1, None
    bs = 64
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(ytr))
        for j in range(0, len(ytr), bs):
            idx = perm[j:j + bs]
            opt.zero_grad()
            loss = F.cross_entropy(model(Xtr_t[idx]), ytr_t[idx], weight=w)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            sv = torch.softmax(model(torch.tensor(Xva, dtype=torch.float32,
                               device=dev)), 1)[:, 1].cpu().numpy()
        f1 = f1_score(yva, (sv > 0.5).astype(int), zero_division=0)
        if f1 > best:
            best = f1; st = {k: v.detach().clone()
                             for k, v in model.state_dict().items()}
    model.load_state_dict(st)
    model.eval()
    with torch.no_grad():
        s = torch.softmax(model(torch.tensor(Xte, dtype=torch.float32,
                          device=dev)), 1)[:, 1].cpu().numpy()
    return M.classification_metrics(yte, (s > 0.5).astype(int), s)


def run():
    df = D.load()
    agg = {"QCNN (paper)": {}, "ClassicalCNN (same front-end)": {}}
    for seed in SEEDS:
        Xtr, ytr = _balanced(df, "train", TRAIN_N, 10 + seed)
        Xva, yva = _balanced(df, "train", VAL_N, 50 + seed)
        Xte, yte = _balanced(df, "test", TEST_N, 90 + seed)
        print(f"[seed {seed}] tr/va/te = {len(ytr)}/{len(yva)}/{len(yte)}",
              flush=True)
        torch.manual_seed(seed)
        for name, model, dev in [
            ("QCNN (paper)", QCNN(), DEV_Q),
            ("ClassicalCNN (same front-end)", ClassicalCNN(),
             "cuda" if torch.cuda.is_available() else "cpu"),
        ]:
            m = train_eval(model, Xtr, ytr, Xva, yva, Xte, yte, dev)
            for k, v in m.items():
                agg[name].setdefault(k, []).append(v)
            print(f"  {name:30s} F1={m['F1']:.3f} AUPR={m['AUPR']:.3f}",
                  flush=True)
    return agg


def _fmt(agg):
    cols = ["ACC", "BAL_ACC", "F1", "MCC", "AUROC", "AUPR"]
    head = f"{'MODEL':<32}" + "".join(f"{c:>16}" for c in cols)
    print(head); print("-" * len(head))
    for name, d in agg.items():
        row = f"{name:<32}"
        for c in cols:
            v = np.array(d[c])
            row += f"{v.mean():>9.3f}+-{v.std():<5.3f}"
        print(row)


if __name__ == "__main__":
    print(f"QCNN weights = {_N_WEIGHTS}")
    agg = run()
    print(f"\n===== QCNN (paper) vs Classical, {len(SEEDS)} seeds, "
          f"test n={TEST_N} =====")
    _fmt(agg)
    import json, os
    p = os.path.join(os.path.dirname(__file__), "..", "cache", "qcnn.json")
    with open(p, "w") as f:
        json.dump(agg, f, indent=2, default=float)
    print("\nsaved", p)
