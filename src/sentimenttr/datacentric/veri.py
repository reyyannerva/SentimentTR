"""Araştırma verisi: fit / dev / val (+ ürün adı, yıldız) — test bölümü hiçbir zaman yüklenmez."""

from __future__ import annotations

import hashlib
import io
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sentimenttr import config

PACKAGE = config.PROJECT_ROOT / "data" / "export" / "sentimenttr_g57_colab_paketi.zip"
PROCESSED = config.PROJECT_ROOT / "data" / "processed" / "reviews_cleaned.csv"
SPLITS = config.PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
LABELS = ("Olumsuz", "Nötr", "Olumlu")


class ResearchDataError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load() -> pd.DataFrame:
    from sentimenttr.transformer_integration import mask_mentions

    z = zipfile.ZipFile(PACKAGE)
    data = pd.read_csv(io.BytesIO(z.read("data/sentimenttr_colab_v1.csv")), keep_default_na=False)
    views = pd.read_csv(io.BytesIO(z.read("data/g37_text_views.csv")), keep_default_na=False)
    data = data.merge(views, on=["split", "sample_index"], how="left", validate="one_to_one")
    if "test" in set(data["split"]):
        raise ResearchDataError("Pakette test bölümü var.")
    proc = pd.read_csv(PROCESSED, keep_default_na=False,
                       usecols=["review_id", "product_name", "review_body", "clean_text", "review_rating"])
    split = pd.read_csv(SPLITS, usecols=["review_id", "split"])
    split = split[split["split"].isin(["train", "validation"])]  # test satırları burada atılır
    proc = proc.merge(split, on="review_id", how="inner", validate="one_to_one")
    parts = []
    for name in ("train", "validation"):
        p = proc[proc["split"] == name].sort_values("review_id", kind="mergesort").reset_index(drop=True)
        d = data[data["split"] == name].sort_values("sample_index").reset_index(drop=True)
        if len(p) != len(d) or not (p["clean_text"].map(mask_mentions).to_numpy() == d["text"].to_numpy()).all():
            raise ResearchDataError(f"{name}: review_id sırası ile sample_index sırası metin düzeyinde eşleşmiyor.")
        if not (p["review_rating"].to_numpy() == d["rating"].to_numpy()).all():
            raise ResearchDataError(f"{name}: yıldız hizalaması bozuk.")
        d["review_id"] = p["review_id"].to_numpy()
        d["product_name"] = p["product_name"].to_numpy()
        d["raw_text"] = p["review_body"].to_numpy()
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    out["product_id"] = pd.factorize(out["product_name"])[0]
    return out


def load_research_frames() -> dict[str, pd.DataFrame]:
    """fit / dev / val. ``rating`` yalnız analiz içindir; hiçbir model girdisinde kullanılmaz."""
    d = _load()
    tr = d[d["split"] == "train"]
    frames = {"fit": tr[tr["dev_holdout"] == 0].reset_index(drop=True),
              "dev": tr[tr["dev_holdout"] == 1].reset_index(drop=True),
              "val": d[d["split"] == "validation"].reset_index(drop=True)}
    if set(frames["fit"]["group"]) & set(frames["dev"]["group"]):
        raise ResearchDataError("fit/dev grup çakışması")
    return frames


def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(df["review_id"].astype(str).str.cat(sep=",").encode())
    h.update(df["label_id"].astype(str).str.cat(sep="").encode())
    return h.hexdigest()[:16]


def internal_folds(df: pd.DataFrame, k: int = 5, by: str = "group", seed: int = 42) -> np.ndarray:
    """Yalnız fit içinde, grup-ayrık ve sınıf-tabakalı k kat (``by``: metin grubu ya da ürün)."""
    from sklearn.model_selection import StratifiedGroupKFold

    f = np.full(len(df), -1)
    for i, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(
            df, df["label_id"], df[by])):
        f[te] = i
    return f
