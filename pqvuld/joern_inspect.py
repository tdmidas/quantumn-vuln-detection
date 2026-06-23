"""Load Joern-exported GraphML CPGs and summarize node/edge types."""
from __future__ import annotations
import glob
import os
from collections import Counter
import networkx as nx

GML_DIR = os.path.join(os.path.dirname(__file__), "..", "tools", "cpg_graphml")


def main() -> None:
    files = glob.glob(os.path.join(GML_DIR, "**", "export.xml"), recursive=True)
    node_labels: Counter = Counter()
    edge_labels: Counter = Counter()
    total_n = total_e = 0
    biggest = (None, 0)
    for f in files:
        try:
            g = nx.read_graphml(f)
        except Exception as e:  # noqa: BLE001
            print("skip", os.path.basename(f), type(e).__name__)
            continue
        total_n += g.number_of_nodes()
        total_e += g.number_of_edges()
        if g.number_of_nodes() > biggest[1]:
            biggest = (os.path.basename(f), g.number_of_nodes())
        for _, d in g.nodes(data=True):
            node_labels[d.get("labelV") or d.get("label") or "?"] += 1
        for _, _, d in g.edges(data=True):
            edge_labels[d.get("labelE") or d.get("label") or "?"] += 1

    print(f"files: {len(files)}   nodes: {total_n}   edges: {total_e}")
    print("\nNODE labels (top 15):")
    for k, v in node_labels.most_common(15):
        print(f"  {k:28s} {v}")
    print("\nEDGE labels (the CPG layers):")
    for k, v in edge_labels.most_common():
        print(f"  {k:28s} {v}")
    print(f"\nbiggest method graph: {biggest[0]}  ({biggest[1]} nodes)")


if __name__ == "__main__":
    main()
