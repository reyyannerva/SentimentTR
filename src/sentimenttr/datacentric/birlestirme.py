"""G67/G68 — mevcut transformer çıktılarının (yeniden eğitim YOK) dev'de çapraz uydurmalı birleştirilmesi.

Üyeler kayıtlı log-olasılıklardır: T02, G21-R43/R44/MT (+MT'nin 5 yıldızlı başlığı), G57 K1b/K2/K2-S43/K3.
Hiçbiri dev'de eğitilmedi (dev, fit'ten grup-ayrık iç bölümdür); ancak hepsi kontrol noktası seçiminde dev'i kullandı.
Bu yüzden dev skorları iyimserdir ve karar YALNIZ validation'da (bir kez) verilir.

Yöntemler:
- ``mean``      üyelerin olasılık ortalaması + dev ofsetleri
- ``stack``     çok terimli lojistik regresyon (girdi: üyelerin log-olasılıkları), dev'de 5 grup katlı çapraz uydurma;
                C dev'de iç çapraz uydurmayla seçilir; son model tüm dev'de uydurulur ve val'e bir kez uygulanır
- ``ordinal``   MT 5-yıldız başlığından beklenen yıldız E[★]; iki eşik dev'de seçilir (≤t1 Olumsuz, ≥t2 Olumlu)
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config
from sentimenttr.lab import decision
from sentimenttr.transfer import evaluation as E

A = config.PROJECT_ROOT / "artifacts" / "models"
G57 = config.PROJECT_ROOT / "artifacts" / "evaluation" / "g57" / "import"


def lsm(x: np.ndarray) -> np.ndarray:
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def load_members() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    src = {"T02": (A / "g092/T02/logits_dev.npy", A / "g092/T02/logits_validation.npy")}
    for m in ("G21-R43", "G21-R44", "G21-MT"):
        src[m] = (A / f"g21/{m}/logits_dev.npy", A / f"g21/{m}/logits_val.npy")
    src["MT5"] = (A / "g21/G21-MT/logits5_dev.npy", A / "g21/G21-MT/logits5_val.npy")
    for r in ("K1b", "K2", "K2-S43", "K3"):
        hits = glob.glob(str(G57 / "*" / "runs" / r))
        if hits:
            src[r] = (Path(hits[0]) / "logp_dev.npy", Path(hits[0]) / "logp_val.npy")
    return {k: (lsm(np.load(a).astype(np.float64)), lsm(np.load(b).astype(np.float64))) for k, (a, b) in src.items()}


def group_folds(groups: np.ndarray, k: int = 5, salt: str = "stack") -> np.ndarray:
    import hashlib

    return np.array([int(hashlib.sha256(f"{salt}:{g}".encode()).hexdigest(), 16) % k for g in groups])


def _lr(C: float):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=2000)


def crossfit_stack(X_dev: np.ndarray, y_dev: np.ndarray, folds: np.ndarray, C: float) -> np.ndarray:
    p = np.zeros((len(y_dev), 3))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        p[te] = _lr(C).fit(X_dev[tr], y_dev[tr]).predict_proba(X_dev[te])
    return p


def stack(X_dev: np.ndarray, y_dev: np.ndarray, X_val: np.ndarray, groups_dev: np.ndarray,
          grid=(0.01, 0.03, 0.1, 0.3, 1.0)) -> dict[str, Any]:
    """C seçimi: dış katlarla aynı olmayan iç katlarda çapraz uydurmalı, ofset-adil Macro-F1."""
    inner = group_folds(groups_dev, 5, "inner")
    off_folds = group_folds(groups_dev, 2, "offset")
    scores = {}
    for C in grid:
        p = crossfit_stack(X_dev, y_dev, inner, C)
        scores[C] = E.crossfit_offset_score(p, y_dev, off_folds, grid=decision.OFFSET_GRID)
    C = max(scores, key=scores.get)
    outer = group_folds(groups_dev, 5, "outer")
    p_dev_cf = crossfit_stack(X_dev, y_dev, outer, C)
    p_val = _lr(C).fit(X_dev, y_dev).predict_proba(X_val)
    return {"C": C, "C_scores": scores, "p_dev": p_dev_cf, "p_val": p_val}


def expected_star(logp5: np.ndarray) -> np.ndarray:
    return (np.exp(logp5) * np.arange(1, 6)).sum(1)


def fit_ordinal(es_dev: np.ndarray, y_dev: np.ndarray) -> tuple[float, float]:
    best, bt = -1.0, (2.5, 3.5)
    for t1 in np.arange(1.8, 3.6, 0.05):
        for t2 in np.arange(t1 + 0.1, 4.6, 0.05):
            pred = np.where(es_dev <= t1, 0, np.where(es_dev >= t2, 2, 1))
            f = decision.macro_f1(y_dev, pred)
            if f > best:
                best, bt = f, (float(t1), float(t2))
    return bt


def ordinal_pred(es: np.ndarray, t: tuple[float, float]) -> np.ndarray:
    return np.where(es <= t[0], 0, np.where(es >= t[1], 2, 1))
