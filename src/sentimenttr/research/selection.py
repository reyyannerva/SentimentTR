"""G33 — önceden kaydedilmiş ölçütlerle şeffaf aday seçimi (yalnızca geliştirme verisi).

Kullanılan kümeler:

* **dev** (train içi grup-ayrık %10, 7.441 kayıt): kontrol noktası / erken durdurma ve dev sıralaması.
* **validation** (15.949 kayıt): aday–referans karşılaştırma kümesi. Önceki aşamalarda defalarca görüldüğü için
  *bağımsız* değildir; sonuçlar "geliştirme sonucu" olarak etiketlenir.
* **özgün test**: kilitli; bu modül test verisine hiçbir koşulda erişmez.

Yükseltme ölçütleri (``docs/g33_deney_protokolu.md`` §5; G17 protokolüyle uyumlu, aday değerlendirmesinden önce yazıldı):

1. Validation Macro-F1 ≥ referans (A01 tohum ortalaması; tek tohumda üst değer) + 0,01.
2. Hiçbir sınıfta F1 düşüşü > 0,01.
3. Dengeli doğruluk referanstan düşük değil.
4. Grup-bootstrap %95 GA alt sınırı > 0 (Holm düzeltmeli tek yönlü p < 0,05, aday sayısı kadar karşılaştırma).
5. Dev Macro-F1 de referanstan yüksek (iki geliştirme kümesinde tutarlılık).
6. Kalibrasyon: sıcaklık ölçekleme sonrası ECE ≤ 0,05 (dev'de uydurulur, validation'da ölçülür).
7. CPU gecikmesi ≤ 60 ms (tek yorum medyanı), model boyutu ≤ 1,5 GB.
8. Birden çok tohum varsa tohum ortalaması da 1. ölçütü sağlamalı.

Hiçbir aday ölçütleri sağlamazsa G092-T02 dağıtımda kalır. Seçim otomatik dağıtım yapmaz.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CLASS_ORDER = ["Olumsuz", "Nötr", "Olumlu"]
CRITERIA = {"min_macro_gain": 0.01, "max_class_f1_drop": 0.01, "alpha": 0.05, "max_ece": 0.05,
            "max_latency_ms": 60.0, "max_size_gb": 1.5}


def macro_f1_per_class(y: np.ndarray, pred: np.ndarray, k: int = 3) -> np.ndarray:
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)


def group_bootstrap_diff(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray,
                         reps: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Eşleştirilmiş grup-bootstrap: Macro-F1(a) − Macro-F1(b). Gruplar (aynı metin grubu) birlikte örneklenir."""
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(inverse.max() + 2))
    members = [order[bounds[g]:bounds[g + 1]] for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    d, dc = np.empty(reps), np.empty((reps, 3))
    for r in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        fa, fb = macro_f1_per_class(y[idx], pred_a[idx]), macro_f1_per_class(y[idx], pred_b[idx])
        d[r], dc[r] = fa.mean() - fb.mean(), fa - fb
    p_one_sided = float((np.sum(d <= 0) + 1) / (reps + 1))
    return {"macro_f1_diff_mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "class_diff_ci95": {c: [float(np.percentile(dc[:, i], 2.5)), float(np.percentile(dc[:, i], 97.5))]
                                for i, c in enumerate(CLASS_ORDER)},
            "p_one_sided": p_one_sided, "reps": reps}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm–Bonferroni adım adım düzeltme. Düzeltilmiş p değerleri monoton yapılır."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[name] = {"p": p, "p_holm": running, "reject": running < alpha}
    return out


def pareto_front(rows: list[dict[str, Any]], maximize: str = "macro_f1", minimize: tuple[str, ...] = ("latency_ms",)) -> list[str]:
    """Hiçbir başka aday tarafından (daha yüksek F1 ve daha düşük maliyet) baskılanmayan adaylar."""
    front = []
    for a in rows:
        dominated = False
        for b in rows:
            if b is a:
                continue
            better_or_eq = b[maximize] >= a[maximize] and all(b.get(m, np.inf) <= a.get(m, np.inf) for m in minimize)
            strictly = b[maximize] > a[maximize] or any(b.get(m, np.inf) < a.get(m, np.inf) for m in minimize)
            if better_or_eq and strictly:
                dominated = True
                break
        if not dominated:
            front.append(a["experiment_id"])
    return front


def evaluate_candidate(cand: dict[str, Any], ref: dict[str, Any], boot: dict[str, Any], holm_row: dict[str, Any],
                       *, n_seeds_cand: int = 1, ref_upper_macro: float | None = None) -> dict[str, Any]:
    """``cand``/``ref``: {'validation': özet, 'dev': özet, 'ece_after_ts': float, 'latency_ms': float, 'size_gb': float}."""
    cv, rv = cand["validation"], ref["validation"]
    ref_macro = ref_upper_macro if (n_seeds_cand == 1 and ref_upper_macro is not None) else rv["macro_f1"]
    drops = {c: rv[f"f1_{c}"] - cv[f"f1_{c}"] for c in CLASS_ORDER}
    checks = {
        "macro_gain_ok": cv["macro_f1"] >= ref_macro + CRITERIA["min_macro_gain"],
        "class_drop_ok": all(v <= CRITERIA["max_class_f1_drop"] for v in drops.values()),
        "balanced_accuracy_ok": cv["balanced_accuracy"] >= rv["balanced_accuracy"],
        "bootstrap_ok": boot["ci95"][0] > 0 and holm_row["reject"],
        "dev_consistent_ok": cand["dev"]["macro_f1"] > ref["dev"]["macro_f1"],
        "calibration_ok": cand.get("ece_after_ts") is None or cand["ece_after_ts"] <= CRITERIA["max_ece"],
        "latency_ok": cand.get("latency_ms") is None or cand["latency_ms"] <= CRITERIA["max_latency_ms"],
        "size_ok": cand.get("size_gb") is None or cand["size_gb"] <= CRITERIA["max_size_gb"],
    }
    unknown = [k for k in ("ece_after_ts", "latency_ms", "size_gb") if cand.get(k) is None]
    reasons = [k for k, v in checks.items() if not v]
    return {"checks": checks, "class_f1_drops": {k: round(v, 4) for k, v in drops.items()},
            "macro_threshold": round(ref_macro + CRITERIA["min_macro_gain"], 4),
            "eligible": not reasons and not unknown, "rejection_reasons": reasons,
            "unmeasured": unknown}


def best_development_candidate(results: list[dict[str, Any]]) -> str | None:
    """CONFIRMATION profili için: referans dışı, dev Macro-F1'i en yüksek tamamlanmış deney (validation kullanılmaz)."""
    done = [r for r in results if r.get("status") == "completed" and not r["experiment_id"].startswith("A01")]
    if not done:
        return None
    return max(done, key=lambda r: r["metrics"]["dev"]["macro_f1"])["experiment_id"]


def select(candidates: dict[str, dict[str, Any]], reference_id: str, y_val: np.ndarray, groups_val: np.ndarray,
           preds_val: dict[str, np.ndarray], reps: int = 2000, reference_upper_macro: float | None = None,
           seeds_per_candidate: dict[str, int] | None = None) -> dict[str, Any]:
    """Tüm adayları referansa karşı değerlendirir; uygun olanlar arasında en yüksek validation Macro-F1'i önerir."""
    ref = candidates[reference_id]
    others = [k for k in candidates if k != reference_id]
    boots = {k: group_bootstrap_diff(y_val, preds_val[k], preds_val[reference_id], groups_val, reps=reps) for k in others}
    holm_rows = holm({k: b["p_one_sided"] for k, b in boots.items()}, CRITERIA["alpha"]) if others else {}
    seeds_per_candidate = seeds_per_candidate or {}
    decisions = {k: evaluate_candidate(candidates[k], ref, boots[k], holm_rows[k], n_seeds_cand=seeds_per_candidate.get(k, 1),
                                       ref_upper_macro=reference_upper_macro) for k in others}
    for k in others:
        decisions[k]["bootstrap"] = {"diff": round(boots[k]["macro_f1_diff_mean"], 4),
                                     "ci95": [round(x, 4) for x in boots[k]["ci95"]],
                                     "p_one_sided": round(boots[k]["p_one_sided"], 4),
                                     "p_holm": round(holm_rows[k]["p_holm"], 4)}
    eligible = [k for k, d in decisions.items() if d["eligible"]]
    rows = [{"experiment_id": k, "macro_f1": c["validation"]["macro_f1"], "latency_ms": c.get("latency_ms") or np.inf}
            for k, c in candidates.items()]
    recommended = max(eligible, key=lambda k: candidates[k]["validation"]["macro_f1"]) if eligible else None
    return {"reference": reference_id, "decisions": decisions, "eligible": eligible,
            "rejected": {k: d["rejection_reasons"] or [f"ölçülmedi: {d['unmeasured']}"] for k, d in decisions.items() if not d["eligible"]},
            "pareto_front": pareto_front(rows), "recommended": recommended,
            "keep_deployed_T02": recommended is None, "test_partition_accessed": False,
            "note": "Seçim yalnızca dev ve validation (geliştirme) verisiyle yapıldı; dağıtım otomatik değiştirilmez."}
