"""G63 — etiket kalitesi: Confident Learning (Northcutt, Jiang & Chuang 2021, JAIR 70) ve insan inceleme kuyrukları.

cleanlab kurulmaya çalışıldı; NumPy < 2 bağımlılığı projenin sabitlenmiş NumPy 2.2.6 ortamını bozduğu için kaldırıldı.
Yöntem burada yayındaki tanımıyla uygulanmıştır ve birim testle doğrulanır:

- sınıf eşiği t_j = ortalama p̂(j | x), x ∈ {etiketi j olanlar}
- güvenli ortak dağılım C[i][j]: etiketi i olan ve p̂(j|x) ≥ t_j olan örnekler (birden çok j geçerse en yüksek p̂)
- kalibrasyon: satırlar gözlenen sınıf sayılarına ölçeklenir → Q (ortak dağılım tahmini)
- ``prune_by_noise_rate``: her (i, j≠i) hücresi için, etiketi i olanlar arasından p̂(j) − p̂(i) marjı en büyük
  n·Q[i][j] örnek "olası etiket sorunu" olarak işaretlenir.

Bayrak bir HÜKÜM DEĞİLDİR: etiketler değiştirilmez, kayıt silinmez. Bayrak yalnız insan incelemesi önceliği ve
(onaylanırsa) ağırlıklandırma deneyleri içindir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = ("Olumsuz", "Nötr", "Olumlu")


def thresholds(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([p[y == j, j].mean() for j in range(p.shape[1])])


def confident_joint(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = p.shape[1]
    t = thresholds(p, y)
    above = p >= t[None, :]
    C = np.zeros((k, k), dtype=int)
    for n in range(len(y)):
        js = np.flatnonzero(above[n])
        if len(js):
            C[y[n], js[np.argmax(p[n, js])]] += 1
    return C


def calibrated_joint(C: np.ndarray, y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=C.shape[0]).astype(float)
    rows = C.sum(1, keepdims=True).astype(float)
    Q = C / np.maximum(rows, 1) * counts[:, None]
    return Q / Q.sum()


def find_issues(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """prune_by_noise_rate. Dönüş: bool bayraklar + tanı bilgisi (C, Q, gürültü oranları)."""
    C = confident_joint(p, y)
    Q = calibrated_joint(C, y)
    n = len(y)
    flags = np.zeros(n, bool)
    for i in range(p.shape[1]):
        idx = np.flatnonzero(y == i)
        for j in range(p.shape[1]):
            if i == j:
                continue
            m = int(round(n * Q[i, j]))
            if m <= 0:
                continue
            margin = p[idx, j] - p[idx, i]
            top = idx[np.argsort(-margin)[:m]]
            flags[top] = True
    py = Q.sum(1)
    noise = {f"P(gözlenen={CLASSES[i]} | gerçek≠)": round(float(1 - Q[i, i] / py[i]), 4) for i in range(len(py))}
    return flags, {"confident_joint": C.tolist(), "Q": np.round(Q, 5).tolist(), "thresholds": thresholds(p, y).round(4).tolist(),
                   "class_noise_share": noise}


def self_confidence(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return p[np.arange(len(y)), y]


def entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-12, 1)
    return -(q * np.log(q)).sum(1)


def categorize(df: pd.DataFrame) -> pd.Series:
    """İnceleme için ÖNERİLEN kategori (hipotez; insan kararı değildir).

    1 olası etiketleme tutarsızlığı · 2 dilsel belirsizlik · 3 yetersiz bilgi · 4 olası model hatası ·
    5 olası ön işleme sorunu · 6 belirsiz / insan incelemesi gerekli
    """
    out = []
    for r in df.itertuples():
        if r.preproc_risk:
            out.append("5_olası_ön_işleme_sorunu")
        elif r.n_words <= 3:
            out.append("3_yetersiz_bilgi")
        elif r.group_conflict or (r.self_conf < 0.05 and r.n_words >= 6):
            out.append("1_olası_etiketleme_tutarsızlığı")
        elif r.contrast or (r.pos_cue and r.neg_cue):
            out.append("2_dilsel_belirsizlik")
        elif r.self_conf >= 0.25:
            out.append("4_olası_model_hatası")
        else:
            out.append("6_belirsiz_insan_incelemesi")
    return pd.Series(out, index=df.index)
