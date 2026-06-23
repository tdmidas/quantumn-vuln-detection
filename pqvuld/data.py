"""PyCode-Vul data loading and unification.

The HF dataset ships two CSVs with *different* column names:
  - train: label, vulnerable_function_source, patched_function_source
  - test : class, function_code,              patched_function_source

We unify to columns: code, patch, label, repo, cwe, split.
We also expose:
  - official split (random function-level; full repo overlap -> optimistic)
  - grouped/leave-repos-out split (no shared repo -> leakage-controlled)
and a mask of genuine fix pairs (code != patch, both present) used by the
patch-contrastive objective.
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "S-AIR-L/PyCode-Vul"
TRAIN_CSV = "PyCode_Vul- train-set.csv"
TEST_CSV = "PyCode_Vul test-set.csv"


def _load_raw() -> pd.DataFrame:
    tr = pd.read_csv(hf_hub_download(REPO, TRAIN_CSV, repo_type="dataset"))
    te = pd.read_csv(hf_hub_download(REPO, TEST_CSV, repo_type="dataset"))
    tr = tr.rename(columns={"vulnerable_function_source": "code", "label": "label"})
    te = te.rename(columns={"function_code": "code", "class": "label"})
    tr["split"] = "train"
    te["split"] = "test"
    keep = ["code", "patched_function_source", "label", "repo",
            "predicted_cwe_ids", "split"]
    df = pd.concat([tr[keep], te[keep]], ignore_index=True)
    df = df.rename(columns={"patched_function_source": "patch",
                            "predicted_cwe_ids": "cwe"})
    return df


# Bandit catch-all / non-informative CWE buckets to drop in per-category analysis
NOISY_CWE = {"CWE-703", "CWE-Unknown", "UNKNOWN", "nan", "CWE-605"}


def load() -> pd.DataFrame:
    """Return cleaned, unified dataframe with a stable integer index `uid`."""
    df = _load_raw()
    df["code"] = df["code"].astype(str)
    df["patch"] = df["patch"].astype(str)
    df = df[df["code"].str.strip().str.len() > 0].copy()
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    # genuine before/after fix pair: both present and actually different
    code_s = df["code"].str.strip()
    patch_s = df["patch"].str.strip()
    df["has_pair"] = (
        (patch_s.str.len() > 0)
        & (patch_s != "nan")
        & (code_s != patch_s)
    )
    df = df.reset_index(drop=True)
    df["uid"] = np.arange(len(df))
    return df


def texts_for_embedding(df: pd.DataFrame) -> tuple[list[str], dict]:
    """Deduplicate all code+patch strings so each unique snippet is embedded once.

    Returns the list of unique texts and a {sha1 -> row index} map.
    """
    texts = pd.unique(pd.concat([df["code"], df.loc[df["has_pair"], "patch"]]))
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    key2idx = {hashlib.sha1(t.encode("utf-8", "ignore")).hexdigest(): i
               for i, t in enumerate(texts)}
    return texts, key2idx


def sha(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8", "ignore")).hexdigest()


def grouped_split(df: pd.DataFrame, holdout_repos: list[str]) -> pd.Series:
    """Leave-repos-out boolean mask: True = test (no repo overlap with train)."""
    return df["repo"].isin(holdout_repos)


if __name__ == "__main__":
    df = load()
    print("rows:", len(df))
    print("label dist:", df["label"].value_counts().to_dict())
    print("fix pairs:", int(df["has_pair"].sum()))
    print("repos:", df["repo"].nunique())
    print("official test size:", int((df.split == "test").sum()))
    txts, _ = texts_for_embedding(df)
    print("unique texts to embed:", len(txts))
