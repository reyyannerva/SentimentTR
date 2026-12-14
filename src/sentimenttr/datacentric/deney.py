"""G67 — düşük maliyetli tarama çerçevesi: deney kaydı, TF-IDF modelleri, ofset-adil değerlendirme.

Protokol:

- Modeller YALNIZ fit üzerinde eğitilir. Tarama kararları dev'de (fit'ten grup-ayrık, eğitimden türetilmiş iç bölüm)
  verilir; karar kuralı (sınıf ofsetleri) dev'de çapraz uydurulur.
- Validation yalnız tarama bittikten sonra, seçilen sınırlı aday kümesinde bir kez ölçülür.
- Test bölümü hiçbir aşamada yüklenmez.
- Her deney ``reports/data_centric_research/deney_kaydi.jsonl`` dosyasına hipotez, yapılandırma, veri parmak izi,
  tohum, süre ve metriklerle eklenir.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.lab import decision
from sentimenttr.transfer import evaluation as E

OUT = config.PROJECT_ROOT / "reports" / "data_centric_research"
LOG = OUT / "deney_kaydi.jsonl"
CLASS_W = np.array([2.450295, 2.621188, 0.609949])  # T02 güç ağırlıkları (fit sayılarından; p = 0,5)


@dataclass
class Deney:
    kimlik: str
    hipotez: str
    yapilandirma: dict[str, Any]
    veri_parmak_izi: str
    tohum: int = 42
    sure_sn: float = 0.0
    metrikler: dict[str, Any] = field(default_factory=dict)
    karar: str = ""
    zaman: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def kaydet(self, path: Path = LOG) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self), ensure_ascii=False, default=float) + "\n")


def logp(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-9, 1.0)).astype(np.float32)


def dev_eval(p_dev: np.ndarray, y_dev: np.ndarray, folds: np.ndarray, p_fit: np.ndarray | None = None,
             y_fit: np.ndarray | None = None) -> dict[str, Any]:
    """Dev ham + çapraz uydurmalı ofsetli metrikler; isteğe bağlı fit (eğitim) metrikleri ve açık."""
    ev = E.evaluate_model(logp(p_dev), y_dev, folds)
    out = {"dev_raw": ev["dev_raw"], "dev_cf": ev["dev_crossfit"], "offsets": ev["offsets"]}
    if p_fit is not None:
        fr = E.short(E.report(y_fit, logp(p_fit), partition="fit"))
        out["fit_macro_f1"] = fr["macro_f1"]
        out["gap_macro_f1"] = round(fr["macro_f1"] - ev["dev_raw"]["macro_f1"], 4)
    return out


def val_eval(p_dev: np.ndarray, y_dev: np.ndarray, folds: np.ndarray, p_val: np.ndarray, y_val: np.ndarray) -> dict[str, Any]:
    ev = E.evaluate_model(logp(p_dev), y_dev, folds, logp(p_val), y_val)
    pred = decision.apply_offsets(p_val, np.array(ev["offsets"]))
    return {"dev_cf": ev["dev_crossfit"], "val_raw": ev["val_raw"], "val_offset": ev["val_offset"],
            "offsets": ev["offsets"], "val_confusion_offset": ev["val_offset_full"]["confusion_matrix"], "_pred": pred}


# ============================================================================================ TF-IDF modelleri


def tfidf_lr(train_text: pd.Series, y: np.ndarray, apply: dict[str, pd.Series], *, word=(1, 2), char=(2, 5),
             C: float = 4.0, weights: np.ndarray | None = CLASS_W, sample_weight: np.ndarray | None = None,
             extra_train: np.ndarray | None = None, extra_apply: dict[str, np.ndarray] | None = None,
             max_features: int = 400_000) -> dict[str, np.ndarray]:
    """Sözcük + karakter TF-IDF → çok terimli lojistik regresyon. Yalnız ``train_text`` üzerinde uydurulur."""
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vecs = []
    if word:
        vecs.append(TfidfVectorizer(ngram_range=word, min_df=2, sublinear_tf=True, max_features=max_features,
                                    token_pattern=r"(?u)\b\w+\b|<\w+>|[!?]"))
    if char:
        vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=char, min_df=3, sublinear_tf=True,
                                    max_features=max_features))
    Xtr = sparse.hstack([v.fit_transform(train_text) for v in vecs]).tocsr()
    if extra_train is not None:
        Xtr = sparse.hstack([Xtr, sparse.csr_matrix(extra_train)]).tocsr()
    sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    if weights is not None:
        sw = sw * weights[y]
    clf = LogisticRegression(C=C, max_iter=300, solver="lbfgs", n_jobs=None)
    clf.fit(Xtr, y, sample_weight=sw)
    out = {}
    for k, t in apply.items():
        X = sparse.hstack([v.transform(t) for v in vecs]).tocsr()
        if extra_apply is not None:
            X = sparse.hstack([X, sparse.csr_matrix(extra_apply[k])]).tocsr()
        out[k] = clf.predict_proba(X)
    out["_n_features"] = np.array([Xtr.shape[1]])
    return out


def threads() -> int:
    return int(os.environ.get("SENTIMENTTR_THREADS", "12"))
