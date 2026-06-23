"""Dump every PyCode-Vul function (code + patch) to .py files for one Joern run.

Files: c_<uid>.py (vulnerable/normal code), p_<uid>.py (patched, only fix pairs).
Skips snippets that don't parse so Joern doesn't choke. Writes a manifest.csv
mapping uid -> file, label, cwe, has_pair for downstream alignment.
"""
from __future__ import annotations
import ast
import os
import pandas as pd
from . import data as D

OUT = os.path.join(os.path.dirname(__file__), "..", "tools", "all_py")


def _ok(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    df = D.load()
    rows = []
    nc = npatch = skip = 0
    for _, r in df.iterrows():
        uid = int(r["uid"])
        if _ok(r["code"]):
            with open(os.path.join(OUT, f"c_{uid}.py"), "w",
                      encoding="utf-8") as f:
                f.write(r["code"].rstrip() + "\n")
            nc += 1
            has_p = False
            if r["has_pair"] and _ok(r["patch"]):
                with open(os.path.join(OUT, f"p_{uid}.py"), "w",
                          encoding="utf-8") as f:
                    f.write(r["patch"].rstrip() + "\n")
                npatch += 1
                has_p = True
            rows.append({"uid": uid, "label": int(r["label"]),
                         "cwe": r["cwe"], "repo": r["repo"],
                         "split": r["split"], "has_pair": has_p})
        else:
            skip += 1
    man = pd.DataFrame(rows)
    man.to_csv(os.path.join(OUT, "..", "manifest.csv"), index=False)
    print(f"wrote {nc} code files, {npatch} patch files, skipped {skip}")
    print(f"manifest rows: {len(man)}  -> tools/manifest.csv")


if __name__ == "__main__":
    main()
