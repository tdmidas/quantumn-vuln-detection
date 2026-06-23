"""Dump a few PyCode-Vul functions to .py files for Joern to parse."""
from __future__ import annotations
import os
from . import data as D

OUT = os.path.join(os.path.dirname(__file__), "..", "tools", "samples")


def main(n: int = 5) -> None:
    os.makedirs(OUT, exist_ok=True)
    df = D.load()
    vuln = df[df.label == 1].head(n)
    for i, (_, row) in enumerate(vuln.iterrows()):
        path = os.path.join(OUT, f"sample_{i}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(row["code"].rstrip() + "\n")
        print(f"wrote {path}  ({len(row['code'])} chars, cwe={row['cwe']})")


if __name__ == "__main__":
    main()
