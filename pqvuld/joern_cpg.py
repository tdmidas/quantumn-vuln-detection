"""Real Joern CPG loader (replaces the pure-Python `cpg.build_cpg`).

Joern parsed every PyCode-Vul function (tools/all_py/c_<uid>.py) into one big
`all.cpg.bin`. `tools/export_cpg_full.sc` dumps each method to a compact TSV
line with the Joern CPG layers:

    <filename>\t<id:label;...>\t<ast a>b;...>\t<cfg a>b;...>\t<ddg a>b;...>

We parse that into a COMPACT per-uid representation and cache it:

    uid -> (labels:list[str], src:int32[], dst:int32[], etype:int8[])

Node ids are remapped to 0..n-1; `labels[i]` is Joern's semantic node type
(METHOD, CALL, IDENTIFIER, ...); edges carry an etype code into _ET. `get(uid)`
rebuilds a `networkx.MultiDiGraph` on demand. This avoids pickling 17k heavy
networkx graphs at once (which needs >13 GB RAM); the compact cache is ~350 MB.

Layer provenance:
  - AST, CFG  : straight from Joern.
  - DDG       : Joern REACHING_DEF, materialized by re-running the OSS dataflow
                overlay after detaching the broken METHOD_REF nodes that would
                otherwise crash it (see tools/export_cpg_full.sc).
  - CDG       : control dependence, computed here from the Joern CFG via
                post-dominators (Ferrante et al. 1987).
"""
from __future__ import annotations
import os
import pickle
import re
import sys
import numpy as np
import networkx as nx

CACHE = os.path.join(os.path.dirname(__file__), "..", "cache")
TSV = os.path.join(CACHE, "joern_cpg.tsv")
PKL = os.path.join(CACHE, "joern_cpg_compact.pkl")

_ET = ("AST", "CFG", "DDG", "CDG")
_ETC = {n: i for i, n in enumerate(_ET)}

# code files are c_<uid>.py ; patches p_<uid>.py are ignored
_UID_RE = re.compile(r"^c_(\d+)\.py$")

_GRAPHS: dict | None = None
_VOCAB: dict[str, int] | None = None


def _uid_of(filename: str) -> int | None:
    m = _UID_RE.match(os.path.basename(str(filename)))
    return int(m.group(1)) if m else None


def _add_cdg(g: nx.MultiDiGraph) -> None:
    """Add control-dependence (CDG) edges from the Joern CFG via post-dominators
    (Ferrante et al. 1987). A virtual EXIT collects all CFG sinks so methods with
    several returns -- and the merged module/function methods -- share one exit.
    """
    cfg = nx.DiGraph()
    for u, v, d in g.edges(data=True):
        if d.get("etype") == "CFG":
            cfg.add_edge(u, v)
    if cfg.number_of_nodes() == 0:
        return
    EXIT = "__EXIT__"
    for s in [n for n in cfg.nodes if cfg.out_degree(n) == 0]:
        cfg.add_edge(s, EXIT)
    try:
        ipdom = nx.immediate_dominators(cfg.reverse(copy=True), EXIT)
    except Exception:  # noqa: BLE001
        return
    for a in list(cfg.nodes):
        if a == EXIT:
            continue
        succ = list(cfg.successors(a))
        if len(succ) < 2:                       # only branch nodes are sources
            continue
        la = ipdom.get(a)
        for b in succ:
            n, seen = b, set()
            while n is not None and n not in (la, a, EXIT) and n not in seen:
                g.add_edge(a, n, etype="CDG")
                seen.add(n)
                nxt = ipdom.get(n)
                if nxt == n:
                    break
                n = nxt


def _finalize(recs):
    """Turn all TSV records for one uid into the compact tuple."""
    label_of = {}
    for rec in recs:
        for tok in rec[0].split(";"):
            if tok:
                nid, _, lab = tok.partition(":")
                label_of[nid] = sys.intern(lab)
    idx = {nid: i for i, nid in enumerate(label_of)}
    labels = list(label_of.values())             # labels[i] <-> idx value i

    g = nx.MultiDiGraph()
    for i, lab in enumerate(labels):
        g.add_node(i, label=lab)
    for rec in recs:
        for col_i, et in ((1, "AST"), (2, "CFG"), (3, "DDG")):
            if len(rec) > col_i:
                for tok in rec[col_i].split(";"):
                    if tok:
                        a, _, b = tok.partition(">")
                        ia, ib = idx.get(a), idx.get(b)
                        if ia is not None and ib is not None:
                            g.add_edge(ia, ib, etype=et)
    _add_cdg(g)                                  # adds CDG edges (int nodes)

    m = g.number_of_edges()
    src = np.empty(m, np.int32)
    dst = np.empty(m, np.int32)
    et = np.empty(m, np.int8)
    for k, (u, v, d) in enumerate(g.edges(data=True)):
        src[k], dst[k], et[k] = u, v, _ETC[d["etype"]]
    return labels, src, dst, et


def parse_tsv(tsv: str = TSV) -> dict:
    """Parse the Joern TSV into {uid -> compact tuple}, one uid at a time."""
    from collections import defaultdict
    groups: dict[int, list] = defaultdict(list)
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            uid = _uid_of(parts[0])
            if uid is not None:
                groups[uid].append(parts[1:])
    out = {}
    for uid in list(groups.keys()):
        out[uid] = _finalize(groups.pop(uid))    # free strings as we go
    return out


def build_cache(force: bool = False) -> None:
    if os.path.exists(PKL) and not force:
        return
    if not os.path.exists(TSV):
        raise FileNotFoundError(
            f"{TSV} not found - run the Joern export first:\n"
            f"  set CPG_PATH / OUT_PATH and "
            f"joern --script tools/export_cpg_full.sc")
    print(f"[joern_cpg] parsing {os.path.basename(TSV)} -> compact cache ...",
          flush=True)
    graphs = parse_tsv(TSV)
    with open(PKL, "wb") as f:
        pickle.dump(graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[joern_cpg] cached {len(graphs)} CPGs -> {os.path.basename(PKL)}",
          flush=True)


def _ensure() -> dict:
    global _GRAPHS
    if _GRAPHS is None:
        if not os.path.exists(PKL):
            build_cache()
        print(f"[joern_cpg] loading CPG cache {os.path.basename(PKL)} ...",
              flush=True)
        with open(PKL, "rb") as f:
            _GRAPHS = pickle.load(f)
        print(f"[joern_cpg] loaded {len(_GRAPHS)} graphs", flush=True)
    return _GRAPHS


def get(uid: int) -> nx.MultiDiGraph | None:
    """Return the Joern CPG (AST+CFG+DDG+CDG) for a uid, built on demand."""
    data = _ensure().get(int(uid))
    if data is None:
        return None
    labels, src, dst, et = data
    if len(labels) < 2:
        return None
    g = nx.MultiDiGraph()
    for i, lab in enumerate(labels):
        g.add_node(i, label=lab)
    for s, d, e in zip(src.tolist(), dst.tolist(), et.tolist()):
        g.add_edge(s, d, etype=_ET[e])
    return g


def has(uid: int) -> bool:
    data = _ensure().get(int(uid))
    return data is not None and len(data[0]) >= 2


def label_vocab() -> dict[str, int]:
    """{node-label -> 1-based id} over all Joern node types (finite, ~17)."""
    global _VOCAB
    if _VOCAB is None:
        labels = set()
        for data in _ensure().values():
            labels.update(data[0])
        _VOCAB = {lab: i + 1 for i, lab in enumerate(sorted(labels))}
    return _VOCAB


if __name__ == "__main__":
    import collections
    build_cache(force=True)
    gs = _ensure()
    print("uids:", len(gs))
    sizes = [len(d[0]) for d in gs.values()]
    print("nodes: min/mean/max =",
          min(sizes), sum(sizes) // len(sizes), max(sizes))
    layers = collections.Counter()
    have = collections.Counter()
    for d in gs.values():
        et = d[3]
        for code in range(4):
            c = int((et == code).sum())
            if c:
                layers[_ET[code]] += c
                have[_ET[code]] += 1
    tot = len(gs)
    print("edges by layer:", dict(layers))
    print("graphs with each layer:",
          {k: f"{v} ({100*v//tot}%)" for k, v in have.items()})
    print("vocab (node types):", len(label_vocab()))
