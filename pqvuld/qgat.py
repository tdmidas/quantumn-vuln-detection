"""Quantum GAT vs Classical GAT -- head-to-head, multi-seed.

Lean QGAT: each layer does classical GAT neighbour-aggregation into n_qubits
features, then a PARAMETERIZED QUANTUM CIRCUIT (VQC, TorchLayer) transforms the
node (angle-embed -> entangling layers -> <Z> readout). Small n_qubits + shallow
to dodge barren plateaus.

Fair control: 'ClassGAT-matched' replaces ONLY the VQC with a Linear(n_q->n_q)
of the same width, same everything else -> isolates the quantum node-transform.
Also reports 'ClassGAT-big' (wide classical GAT) as the strong reference.

This directly tests G1: can a quantum graph encoder match/beat a classical GAT?
Honest prior expectation: tie or slightly worse, and slower.
"""
from __future__ import annotations
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

from . import data as D
from . import metrics as M
from .pagvul import build_vocab, make_split

warnings.filterwarnings("ignore")
N_Q, Q_LAYERS = 6, 2
TRAIN_N, VAL_N, TEST_N = 600, 150, 400
EPOCHS, SEEDS = 25, [0, 1, 2]
DEV_C = "cuda" if torch.cuda.is_available() else "cpu"
DEV_Q = "cpu"                                   # VQC backprop on CPU (reliable)

# ----- VQC defined once -----
_dev = qml.device("default.qubit", wires=N_Q)


@qml.qnode(_dev, interface="torch", diff_method="backprop")
def _circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_Q))
    qml.BasicEntanglerLayers(weights, wires=range(N_Q))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_Q)]


def _make_qlayer():
    return qml.qnn.TorchLayer(_circuit, {"weights": (Q_LAYERS, N_Q)})


class _MLPHead(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 32), nn.ReLU(),
                                 nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


class QuantumGAT(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab + 1, N_Q)
        self.g1 = GATConv(N_Q, N_Q, heads=2, concat=False)
        self.q1 = _make_qlayer()
        self.g2 = GATConv(N_Q, N_Q, heads=2, concat=False)
        self.q2 = _make_qlayer()
        self.head = _MLPHead(N_Q)

    def encode(self, b):
        h = self.emb(b.x)
        h = torch.tanh(self.g1(h, b.edge_index)) * np.pi
        h = F.elu(self.q1(h))
        h = torch.tanh(self.g2(h, b.edge_index)) * np.pi
        h = F.elu(self.q2(h))
        return global_mean_pool(h, b.batch)

    def forward(self, b):
        return self.head(self.encode(b))


class ClassGATMatched(nn.Module):
    """Same structure, VQC replaced by Linear(n_q->n_q)+ELU."""
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab + 1, N_Q)
        self.g1 = GATConv(N_Q, N_Q, heads=2, concat=False)
        self.l1 = nn.Linear(N_Q, N_Q)
        self.g2 = GATConv(N_Q, N_Q, heads=2, concat=False)
        self.l2 = nn.Linear(N_Q, N_Q)
        self.head = _MLPHead(N_Q)

    def encode(self, b):
        h = self.emb(b.x)
        h = F.elu(self.l1(torch.tanh(self.g1(h, b.edge_index)) * np.pi))
        h = F.elu(self.l2(torch.tanh(self.g2(h, b.edge_index)) * np.pi))
        return global_mean_pool(h, b.batch)

    def forward(self, b):
        return self.head(self.encode(b))


class ClassGATBig(nn.Module):
    def __init__(self, vocab, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab + 1, 32)
        self.g1 = GATConv(32, hid, heads=4, concat=True)
        self.g2 = GATConv(hid * 4, hid, heads=1)
        self.head = _MLPHead(hid)

    def encode(self, b):
        h = self.emb(b.x)
        h = F.elu(self.g1(h, b.edge_index))
        h = F.elu(self.g2(h, b.edge_index))
        return global_mean_pool(h, b.batch)

    def forward(self, b):
        return self.head(self.encode(b))


def train_eval(model, tr, ytr, va, yva, te, yte, dev, epochs=EPOCHS):
    model = model.to(dev)
    w = torch.tensor([1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum()))],
                     device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    loader = DataLoader(tr, batch_size=64, shuffle=True)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for b in loader:
            b = b.to(dev); opt.zero_grad()
            loss = F.cross_entropy(model(b), b.y.view(-1), weight=w)
            loss.backward(); opt.step()
        f1 = _f1(model, va, yva, dev)
        if f1 > best:
            best = f1
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return _metrics(model, te, yte, dev)


@torch.no_grad()
def _scores(model, data, dev):
    model.eval()
    out = [torch.softmax(model(b.to(dev)), 1)[:, 1].cpu().numpy()
           for b in DataLoader(data, batch_size=128)]
    return np.concatenate(out)


def _f1(model, data, y, dev):
    s = _scores(model, data, dev)
    return f1_score(y, (s > 0.5).astype(int), zero_division=0)


def _metrics(model, data, y, dev):
    s = _scores(model, data, dev)
    return M.classification_metrics(y, (s > 0.5).astype(int), s)


def run():
    df = D.load()
    vocab = build_vocab(df[df.split == "train"].sample(2000, random_state=0)
                        ["code"].tolist())
    print(f"vocab={len(vocab)}", flush=True)

    agg = {m: {} for m in ["QuantumGAT", "ClassGAT-matched", "ClassGAT-big"]}
    times = {m: [] for m in agg}
    for seed in SEEDS:
        tr, ytr, _ = make_split(df, "train", TRAIN_N, 10 + seed, vocab)
        va, yva, _ = make_split(df, "train", VAL_N, 50 + seed, vocab)
        te, yte, _ = make_split(df, "test", TEST_N, 90 + seed, vocab)
        print(f"[seed {seed}] graphs tr/va/te = "
              f"{len(ytr)}/{len(yva)}/{len(yte)}", flush=True)
        torch.manual_seed(seed)
        for name, model, dev in [
            ("QuantumGAT", QuantumGAT(len(vocab)), DEV_Q),
            ("ClassGAT-matched", ClassGATMatched(len(vocab)), DEV_C),
            ("ClassGAT-big", ClassGATBig(len(vocab)), DEV_C),
        ]:
            t0 = time.time()
            m = train_eval(model, tr, ytr, va, yva, te, yte, dev)
            dt = time.time() - t0
            times[name].append(dt)
            for k, v in m.items():
                agg[name].setdefault(k, []).append(v)
            print(f"  {name:18s} F1={m['F1']:.3f} AUPR={m['AUPR']:.3f} "
                  f"({dt:.0f}s)", flush=True)
    return agg, times


def _fmt(agg, times):
    cols = ["ACC", "BAL_ACC", "F1", "MCC", "AUROC", "AUPR"]
    head = f"{'MODEL':<20}" + "".join(f"{c:>16}" for c in cols) + f"{'time(s)':>9}"
    print(head); print("-" * len(head))
    for name, d in agg.items():
        row = f"{name:<20}"
        for c in cols:
            v = np.array(d[c])
            row += f"{v.mean():>9.3f}+-{v.std():<5.3f}"
        row += f"{np.mean(times[name]):>9.0f}"
        print(row)


if __name__ == "__main__":
    agg, times = run()
    print(f"\n===== QGAT vs Classical GAT ({len(SEEDS)} seeds, "
          f"test n={TEST_N}) =====")
    _fmt(agg, times)
    import json, os
    p = os.path.join(os.path.dirname(__file__), "..", "cache", "qgat.json")
    with open(p, "w") as f:
        json.dump({"agg": agg, "times": times}, f, indent=2, default=float)
    print("\nsaved", p)
