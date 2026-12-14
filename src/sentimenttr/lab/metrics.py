"""Eksiksiz değerlendirme metrikleri, istatistiksel karşılaştırma ve çok hedefli seçim.

Girdi her zaman **olasılık** (satır toplamı 1) veya log-olasılıktır; argmax kararı ``decision`` modülündeki kurallarla
değiştirilebilir. Farklı veri bölümlerinin metrikleri asla aynı satırda karıştırılmaz (``partition`` alanı zorunludur).
"""

from __future__ import annotations

from typing import Any

import numpy as np

CLASSES = ["Olumsuz", "Nötr", "Olumlu"]


def to_proba(scores: np.ndarray, log: bool = True) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if log:
        s = s - s.max(1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(1, keepdims=True)
    return s / s.sum(1, keepdims=True)


def ece(proba: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def classification_report(y: np.ndarray, proba: np.ndarray, pred: np.ndarray | None = None,
                          partition: str = "?") -> dict[str, Any]:
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_recall_fscore_support)

    y = np.asarray(y, dtype=int)
    proba = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    pred = proba.argmax(1) if pred is None else np.asarray(pred, dtype=int)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    onehot = np.eye(3)[y]
    ap = [float(average_precision_score(onehot[:, c], proba[:, c])) if onehot[:, c].any() else float("nan") for c in range(3)]
    out = {
        "partition": partition, "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)),
        "min_class_f1": float(np.min(f)),
        "macro_pr_auc": float(np.nanmean(ap)),
        "ece": ece(proba, y), "brier": float(((proba - onehot) ** 2).sum(1).mean()),
        "nll": float(-np.log(proba[np.arange(len(y)), y]).mean()),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "predicted_distribution": np.bincount(pred, minlength=3).tolist(),
    }
    for i, c in enumerate(CLASSES):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = float(p[i]), float(r[i]), float(f[i])
        out[f"support_{c}"], out[f"pr_auc_{c}"] = int(s[i]), ap[i]
    return out


def star_report(stars: np.ndarray, proba5: np.ndarray, partition: str = "?") -> dict[str, Any]:
    from sentimenttr.finetune import star_metrics

    out = star_metrics(np.asarray(stars, dtype=int), np.asarray(proba5, dtype=np.float64))
    out["partition"] = partition
    return out


def delta_row(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, float]:
    if cand.get("partition") != ref.get("partition"):
        raise ValueError("Farklı bölümlerin metrikleri karşılaştırılamaz.")
    keys = ["macro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "min_class_f1"] + [f"f1_{c}" for c in CLASSES]
    return {f"Δ{k}": round(cand[k] - ref[k], 4) for k in keys}


# ------------------------------------------------------------------------------------------------ istatistik


def _macro_f1_fast(y, pred):
    cm = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)
    f = np.divide(2 * tp, d, out=np.zeros(3), where=d > 0)
    return f


def group_members(groups: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(inv.max() + 2))
    return [order[bounds[g]:bounds[g + 1]] for g in range(inv.max() + 1)]


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray, reps: int = 2000,
                     seed: int = 42) -> dict[str, Any]:
    """Eşleştirilmiş **grup** bootstrap: aynı metin grubundaki kayıtlar birlikte örneklenir (bağımlılık korunur).
    Macro-F1 ve sınıf F1 farkları (a − b), %95 yüzdelik GA ve tek yönlü p = P(fark ≤ 0)."""
    members = group_members(groups)
    rng = np.random.default_rng(seed)
    d, dc = np.empty(reps), np.empty((reps, 3))
    for r in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        fa, fb = _macro_f1_fast(y[idx], pred_a[idx]), _macro_f1_fast(y[idx], pred_b[idx])
        d[r], dc[r] = fa.mean() - fb.mean(), fa - fb
    return {"diff": float(_macro_f1_fast(y, pred_a).mean() - _macro_f1_fast(y, pred_b).mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "class_diff": {c: float(_macro_f1_fast(y, pred_a)[i] - _macro_f1_fast(y, pred_b)[i]) for i, c in enumerate(CLASSES)},
            "class_ci95": {c: [float(np.percentile(dc[:, i], 2.5)), float(np.percentile(dc[:, i], 97.5))]
                           for i, c in enumerate(CLASSES)},
            "p_one_sided": float((np.sum(d <= 0) + 1) / (reps + 1)), "reps": reps, "unit": "metin grubu"}


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Kesin (binom) McNemar: yalnızca **doğruluk** farkını sınar; Macro-F1 farkının testi DEĞİLDİR."""
    from scipy.stats import binomtest

    a, b = pred_a == y, pred_b == y
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "p_value": float(p),
            "note": "Doğruluk farkı testi; Macro-F1 için grup bootstrap kullanılır."}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    from sentimenttr.research.selection import holm as _holm

    return _holm(pvalues, alpha)


def qwk_bootstrap(stars: np.ndarray, pred: np.ndarray, groups: np.ndarray, reps: int = 1000, seed: int = 42) -> dict[str, Any]:
    from sklearn.metrics import cohen_kappa_score

    members = group_members(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        vals[r] = cohen_kappa_score(stars[idx], pred[idx], weights="quadratic")
    return {"qwk": float(cohen_kappa_score(stars, pred, weights="quadratic")),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "reps": reps}


def seed_summary(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {k: {"n": len(v), "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                "min": float(np.min(v)), "max": float(np.max(v))} for k, v in values.items() if v}


# ------------------------------------------------------------------------------------------------ çok hedefli seçim

OBJECTIVES_MAX = ("macro_f1", "min_class_f1", "f1_Nötr", "f1_Olumsuz", "f1_Olumlu", "accuracy", "balanced_accuracy")
OBJECTIVES_MIN = ("ece_ts", "generalization_gap", "latency_ms", "size_mb")


def pareto_front(rows: list[dict[str, Any]], maximize=OBJECTIVES_MAX, minimize=OBJECTIVES_MIN, tol: float = 1e-9) -> list[str]:
    """Hiçbir aday tarafından baskılanmayan adaylar. Eksik değer: maksimizasyonda −∞, minimizasyonda +∞ (ölçülmemiş
    ölçüt avantaj sağlamaz)."""
    def vec(r):
        return ([r.get(k) if r.get(k) is not None else -np.inf for k in maximize]
                + [-(r.get(k)) if r.get(k) is not None else -np.inf for k in minimize])

    vs = {r["id"]: np.array(vec(r), dtype=float) for r in rows}
    front = []
    for a, va in vs.items():
        dominated = any(np.all(vb >= va - tol) and np.any(vb > va + tol) for b, vb in vs.items() if b != a)
        if not dominated:
            front.append(a)
    return front


PROMOTION = {"min_macro_gain": 0.01, "max_class_f1_drop": 0.01, "max_ece_ts": 0.05, "alpha": 0.05,
             "max_latency_ms": 60.0, "max_size_mb": 1500.0}


def promotion_check(cand: dict[str, Any], ref: dict[str, Any], boot: dict[str, Any], p_holm: float,
                    ref_upper_macro: float | None = None) -> dict[str, Any]:
    """G33 ölçütleri (önceden kayıtlı; değiştirilmedi). ``cand``/``ref``: validation raporu + ``dev_macro_f1``,
    ``ece_ts``, ``latency_ms``, ``size_mb``. Ölçülmemiş ölçüt **geçti sayılmaz**."""
    base = ref_upper_macro if ref_upper_macro is not None else ref["macro_f1"]
    checks = {
        "macro_gain": cand["macro_f1"] >= base + PROMOTION["min_macro_gain"],
        "no_class_drop": all(ref[f"f1_{c}"] - cand[f"f1_{c}"] <= PROMOTION["max_class_f1_drop"] for c in CLASSES),
        "balanced_accuracy": cand["balanced_accuracy"] >= ref["balanced_accuracy"],
        "bootstrap_holm": boot["ci95"][0] > 0 and p_holm < PROMOTION["alpha"],
        "dev_consistent": cand.get("dev_macro_f1", -1) > ref.get("dev_macro_f1", np.inf),
    }
    measured = {"calibration": cand.get("ece_ts"), "latency": cand.get("latency_ms"), "size": cand.get("size_mb")}
    if measured["calibration"] is not None:
        checks["calibration"] = measured["calibration"] <= PROMOTION["max_ece_ts"]
    if measured["latency"] is not None:
        checks["latency"] = measured["latency"] <= PROMOTION["max_latency_ms"]
    if measured["size"] is not None:
        checks["size"] = measured["size"] <= PROMOTION["max_size_mb"]
    unmeasured = [k for k, v in measured.items() if v is None]
    return {"checks": checks, "unmeasured": unmeasured,
            "eligible": all(checks.values()) and not unmeasured,
            "macro_threshold": round(base + PROMOTION["min_macro_gain"], 4)}
