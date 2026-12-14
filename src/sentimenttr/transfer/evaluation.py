r"""Değerlendirme, karar kuralı, füzyon ve istatistiksel karşılaştırma.

**Kontrol noktası seçimi (yalnız dev).** G56 §14.0: ham argmax sıralaması, eşiği kaymış modelleri haksız biçimde
cezalandırır; dev'de uydurulup yine dev'de ölçülen ofsetli skor ise iyimserdir. Burada **çapraz uydurma** kullanılır:
dev, metin grubuna göre deterministik iki kata ayrılır; sınıf ofsetleri (b_Olumsuz, b_Nötr; b_Olumlu = 0) bir katta
uydurulup diğerinde uygulanır, iki katın tahminleri birleştirilip Macro-F1 hesaplanır (``dev_cf_f1``). Bu, dağıtımda
uygulanacak "dev'de uydur → görülmemiş veride uygula" kuralının dürüst bir tahminidir.

**Son karar kuralı.** Ofsetler tüm dev'de uydurulur ve validation'a **bir kez** uygulanır. Ham argmax sonuçları da
her zaman yan yana raporlanır.

**Füzyon.** Üyelerin olasılıklarının ağırlıklı ortalaması (≤ 4 üye, 0,1 ızgara; ``lab.decision``), ağırlık + ofset
dev'de; dürüst dev tahmini yine çapraz uydurmayla.

**Karşılaştırma.** T02'ye karşı eşleştirilmiş grup bootstrap (metin grubu birimi), tüm adaylar üzerinde Holm
düzeltmesi. Terfi ölçütleri önceden sabittir (``PROMOTION``); belirsiz bir kazanç "atılım" sayılmaz.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sentimenttr.lab import decision, metrics

CLASSES = metrics.CLASSES
COARSE_GRID = np.round(np.arange(-2.0, 2.01, 0.2), 2)
PROMOTION = {
    "alpha": 0.05,
    "max_class_f1_drop": 0.01,
    "max_neutral_precision_drop": 0.03,
    "aciklama": ("Aday yalnız şu durumda T02'nin yerine önerilebilir: validation'da T02'ye karşı grup bootstrap %95 GA "
                 "alt sınırı > 0 ve Holm düzeltilmiş p < 0,05; hiçbir sınıf F1'i 0,01'den fazla düşmez; Nötr kesinliği "
                 "0,03'ten fazla düşmez; dev çapraz uydurmalı skor da T02'den yüksektir. Öneri otomatik dağıtım DEĞİLDİR; "
                 "test yalnız tüm tahmin prosedürü kilitlendikten sonra ve sahibinin açık onayıyla ölçülebilir."),
}


def proba(logp: np.ndarray) -> np.ndarray:
    return metrics.to_proba(logp)


def report(y: np.ndarray, logp: np.ndarray, pred: np.ndarray | None = None, partition: str = "?") -> dict[str, Any]:
    rep = metrics.classification_report(y, proba(logp), pred=pred, partition=partition)
    return rep


def short(rep: dict[str, Any]) -> dict[str, float]:
    keys = ["macro_f1", "accuracy", "balanced_accuracy", "min_class_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu",
            "precision_Nötr", "recall_Nötr", "nll", "ece"]
    return {k: round(float(rep[k]), 4) for k in keys if k in rep}


def crossfit_offset_pred(p_dev: np.ndarray, y_dev: np.ndarray, folds: np.ndarray, grid=COARSE_GRID) -> tuple[np.ndarray, list]:
    pred = np.empty(len(y_dev), dtype=int)
    offs = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        b = np.array(decision.fit_offsets(p_dev[tr], y_dev[tr], grid=grid)["offsets"])
        pred[te] = decision.apply_offsets(p_dev[te], b)
        offs.append(b.tolist())
    return pred, offs


def crossfit_offset_score(p_dev: np.ndarray, y_dev: np.ndarray, folds: np.ndarray, grid=COARSE_GRID) -> float:
    pred, _ = crossfit_offset_pred(p_dev, y_dev, folds, grid)
    return decision.macro_f1(y_dev, pred)


def fit_decision(p_dev: np.ndarray, y_dev: np.ndarray) -> np.ndarray:
    return np.array(decision.fit_offsets(p_dev, y_dev)["offsets"])


def evaluate_model(logp_dev: np.ndarray, y_dev: np.ndarray, folds: np.ndarray, logp_val: np.ndarray | None = None,
                   y_val: np.ndarray | None = None) -> dict[str, Any]:
    """Bir modelin tam değerlendirmesi: dev ham + çapraz uydurmalı; val ham + dev ofsetli (val'de uydurma yok)."""
    p_dev = proba(logp_dev)
    cf_pred, cf_offs = crossfit_offset_pred(p_dev, y_dev, folds, grid=decision.OFFSET_GRID)
    b = fit_decision(p_dev, y_dev)
    out: dict[str, Any] = {
        "dev_raw": short(report(y_dev, logp_dev, partition="dev")),
        "dev_crossfit": short(report(y_dev, logp_dev, pred=cf_pred, partition="dev")),
        "crossfit_offsets": cf_offs, "offsets": b.tolist(),
    }
    if logp_val is not None and y_val is not None:
        p_val = proba(logp_val)
        out["val_raw_full"] = report(y_val, logp_val, partition="val")
        out["val_raw"] = short(out["val_raw_full"])
        out["val_offset_full"] = report(y_val, logp_val, pred=decision.apply_offsets(p_val, b), partition="val")
        out["val_offset"] = short(out["val_offset_full"])
    return out


# ============================================================================================ füzyon


def fit_fusion(dev_logps: dict[str, np.ndarray], y_dev: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    names = list(dev_logps)
    if len(names) < 2:
        raise ValueError("Füzyon için en az iki üye gerekir.")
    if len(names) > 4:
        raise ValueError("Füzyon en çok dört üye içindir (aşırı uyumu sınırlamak için).")
    ps = [proba(dev_logps[n]) for n in names]
    # dürüst tahmin: ağırlık + ofset bir katta, ölçüm diğerinde
    cf_pred = np.empty(len(y_dev), dtype=int)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        w = np.array(decision.fit_ensemble_weights([p[tr] for p in ps], y_dev[tr])["weights"])
        mix_tr = np.tensordot(w, np.stack([p[tr] for p in ps]), 1)
        b = np.array(decision.fit_offsets(mix_tr, y_dev[tr], grid=COARSE_GRID)["offsets"])
        cf_pred[te] = decision.apply_offsets(np.tensordot(w, np.stack([p[te] for p in ps]), 1), b)
    w_full = np.array(decision.fit_ensemble_weights(ps, y_dev)["weights"])
    mix = np.tensordot(w_full, np.stack(ps), 1)
    b_full = np.array(decision.fit_offsets(mix, y_dev)["offsets"])
    return {"members": names, "weights": w_full.tolist(), "offsets": b_full.tolist(),
            "dev_crossfit_macro_f1": round(decision.macro_f1(y_dev, cf_pred), 4)}


def apply_fusion(fusion: dict[str, Any], logps: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mix = np.tensordot(np.array(fusion["weights"]), np.stack([proba(logps[n]) for n in fusion["members"]]), 1)
    return mix, decision.apply_offsets(mix, np.array(fusion["offsets"]))


def diversity(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ea, eb = pred_a != y, pred_b != y
    both = (ea & eb).sum()
    return {"disagreement": round(float((pred_a != pred_b).mean()), 4),
            "shared_error_share": round(float(both / max(1, min(ea.sum(), eb.sum()))), 4),
            "neutral_any_correct_recall": round(float(((~ea | ~eb) & (y == 1)).sum() / max(1, (y == 1).sum())), 4)}


# ============================================================================================ istatistik


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = {"p": p, "p_holm": adj, "reject": adj < alpha}
    return out


def compare_to_reference(y: np.ndarray, groups: np.ndarray, preds: dict[str, np.ndarray], ref_pred: np.ndarray,
                         reps: int = 2000) -> dict[str, Any]:
    boots = {k: metrics.paired_bootstrap(y, p, ref_pred, groups, reps=reps) for k, p in preds.items()}
    adj = holm({k: b["p_one_sided"] for k, b in boots.items()})
    return {k: {**boots[k], "p_holm": adj[k]["p_holm"]} for k in boots}


def promotion(cand_val: dict[str, Any], ref_val: dict[str, Any], boot: dict[str, Any], cand_dev_cf: float,
              ref_dev_cf: float) -> dict[str, Any]:
    checks = {
        "bootstrap_holm": boot["ci95"][0] > 0 and boot["p_holm"] < PROMOTION["alpha"],
        "no_class_drop": all(ref_val[f"f1_{c}"] - cand_val[f"f1_{c}"] <= PROMOTION["max_class_f1_drop"] for c in CLASSES),
        "neutral_precision": ref_val["precision_Nötr"] - cand_val["precision_Nötr"] <= PROMOTION["max_neutral_precision_drop"],
        "dev_consistent": cand_dev_cf > ref_dev_cf,
    }
    return {"checks": checks, "eligible": all(checks.values())}
