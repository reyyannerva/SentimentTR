"""G10: Dondurulmuş nihai modelin bağımsız test bölümünde tek seferlik değerlendirilmesi.

Koruma kuralları:
* Nihai model kaydı (``final_model_registry.json``) ve artefakt özetleri doğrulanmadan test okunmaz.
* Test sonuçları seçim, eşik, kalibrasyon veya ön işleme kararlarında kullanılmaz; bu modül hiçbir modeli
  eğitmez ya da ayarlamaz.
* Satır düzeyinde tahminler yalnızca Git dışı ``artifacts/evaluation/g10`` altında, metin içermeden saklanır.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.final_selection import (
    G091_MODEL_PATH,
    LABEL_INDEX,
    fast_f1,
    load_registry,
    verify_frozen_artifacts,
)
from sentimenttr.models import decision_scores, predict_from_scores
from sentimenttr.training import EXPECTED_ASSIGNMENT_FINGERPRINT, verify_frozen_split
from sentimenttr.transformer_integration import TransformerSentimentModel, mask_mentions, softmax

OUTPUT_JSON = config.METRICS_DIR / "final_test_evaluation.json"
OUTPUT_CSV = config.METRICS_DIR / "final_test_comparison.csv"
LOCAL_DIR = config.ARTIFACTS_DIR / "evaluation" / "g10"
FIGURE_DIR = config.FIGURES_DIR / "g10"
BOOTSTRAP_REPS = 2000


class FrozenProtocolError(RuntimeError):
    """Dondurulmuş protokolün ihlali."""


def load_test_partition(connection: sqlite3.Connection, registry: dict[str, Any]) -> pd.DataFrame:
    if not registry.get("selected_model_id") or registry.get("test_partition_accessed_before_freeze") is not False:
        raise FrozenProtocolError("Nihai model dondurulmadan test bölümü açılamaz.")
    frame = pd.read_sql_query(
        "SELECT review_id, clean_text, sentiment_label, text_group_id FROM gold_text_model_input "
        "WHERE split = ? ORDER BY review_id", connection, params=["test"])
    if len(frame) != registry["split"]["test"]:
        raise FrozenProtocolError("Test kayıt sayısı dondurulmuş değerle uyuşmuyor.")
    return frame


def balanced_accuracy(metrics: dict[str, Any]) -> float:
    return float(np.mean([metrics["per_class"][c]["recall"] for c in CLASS_ORDER]))


def normalized_confusion(metrics: dict[str, Any]) -> list[list[float]]:
    cm = np.array(metrics["confusion_matrix"]["values"], dtype=float)
    return (cm / cm.sum(axis=1, keepdims=True)).round(4).tolist()


def group_bootstrap_intervals(y: np.ndarray, p: np.ndarray, groups: np.ndarray, reps: int = BOOTSTRAP_REPS,
                              seed: int = config.RANDOM_SEED) -> dict[str, list[float]]:
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(inverse.max() + 2))
    members = [order[bounds[g]:bounds[g + 1]] for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    stats = {"macro_f1": [], "accuracy": [], **{f"f1_{c}": [] for c in CLASS_ORDER}}
    for _ in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        f = fast_f1(y[idx], p[idx])
        stats["macro_f1"].append(f.mean())
        stats["accuracy"].append(float(np.mean(y[idx] == p[idx])))
        for k, c in enumerate(CLASS_ORDER):
            stats[f"f1_{c}"].append(f[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in stats.items()}


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0, 1, bins + 1)
    table, ece = [], 0.0
    for b in range(bins):
        mask = (confidence > edges[b]) & (confidence <= edges[b + 1]) if b else (confidence <= edges[1])
        if mask.any():
            gap = abs(confidence[mask].mean() - correct[mask].mean())
            ece += gap * mask.mean()
            table.append({"bin": [round(edges[b], 2), round(edges[b + 1], 2)], "n": int(mask.sum()),
                          "mean_confidence": round(float(confidence[mask].mean()), 4),
                          "accuracy": round(float(correct[mask].mean()), 4)})
    return round(float(ece), 4), table


def _summary(name: str, y_true: list[str], pred: np.ndarray, y_codes, groups) -> dict[str, Any]:
    m = evaluate_predictions(y_true, [CLASS_ORDER[i] for i in pred])
    m["balanced_accuracy"] = round(balanced_accuracy(m), 6)
    m["normalized_confusion_matrix"] = normalized_confusion(m)
    m["bootstrap_ci95"] = group_bootstrap_intervals(y_codes, pred, groups)
    m["model"] = name
    return m


def run_final_evaluation(progress=print) -> dict[str, Any]:
    registry = load_registry()
    bundle = verify_frozen_artifacts(registry)
    with sqlite3.connect(config.DB_PATH) as connection:
        split_check = verify_frozen_split(connection, EXPECTED_ASSIGNMENT_FINGERPRINT)
        if split_check["assignment_fingerprint"] != registry["split"]["assignment_fingerprint"]:
            raise FrozenProtocolError("Bölme fingerprint'i kayıtla uyuşmuyor.")
        test = load_test_partition(connection, registry)
    y_true = test["sentiment_label"].tolist()
    y = test["sentiment_label"].map(LABEL_INDEX).to_numpy()
    groups = test["text_group_id"].to_numpy()
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    progress(f"Test kayıtları: {len(test)} — nihai model {registry['selected_model_id']} CPU çıkarımı…")
    cache = LOCAL_DIR / "test_logits_final.npy"
    model = TransformerSentimentModel(bundle)
    transformer_texts = [mask_mentions(t) for t in test["clean_text"]]
    started = time.perf_counter()
    if cache.exists():
        logits = np.load(cache)
        seconds = None
    else:
        logits = model.logits(transformer_texts, batch_size=64, progress=lambda i, n: progress(f"  {i}/{n}"))
        seconds = time.perf_counter() - started
        np.save(cache, logits)
    proba = softmax(logits)
    pred = proba.argmax(1)
    reliability = model.reliability_calibrator.predict(proba.max(1))
    del model

    final = _summary(registry["selected_model_id"], y_true, pred, y, groups)
    correct = (pred == y).astype(float)
    ece_raw, table_raw = expected_calibration_error(proba.max(1), correct)
    ece_cal, table_cal = expected_calibration_error(reliability, correct)
    levels = np.where(reliability >= 0.85, "Yüksek", np.where(reliability >= 0.65, "Orta", "Düşük"))
    by_level = {lvl: {"n": int((levels == lvl).sum()), "share": round(float((levels == lvl).mean()), 4),
                      "accuracy": round(float(correct[levels == lvl].mean()), 4) if (levels == lvl).any() else None}
                for lvl in ("Yüksek", "Orta", "Düşük")}
    final["reliability"] = {
        "ece_max_softmax": ece_raw, "ece_calibrated_reliability": ece_cal,
        "bins_calibrated": table_cal, "bins_raw": table_raw, "by_confidence_level": by_level,
        "note": "Kalibratör yalnızca train içi dev ayrımında fit edildi; testte yalnızca ölçüldü.",
    }
    final["inference"] = {"records": len(test), "cpu_seconds": None if seconds is None else round(seconds, 1),
                          "texts_per_second": None if seconds is None else round(len(test) / seconds, 1)}

    progress("İkincil referanslar (seçimi etkilemez): G091-010 ve çoğunluk tabanı…")
    g091 = joblib.load(G091_MODEL_PATH)
    lex_pred = np.array([LABEL_INDEX[c] for c in predict_from_scores(
        decision_scores(g091.classifier, g091.vectorizer.transform(test["clean_text"].tolist())), g091.offsets)])
    references = {
        "G091-010": _summary("G091-010", y_true, lex_pred, y, groups),
        "E00": _summary("E00 (çoğunluk: Olumlu)", y_true, np.full(len(y), LABEL_INDEX["Olumlu"]), y, groups),
    }
    pd.DataFrame({"review_id": test["review_id"], "true": y, "pred_final": pred, "pred_g091_010": lex_pred,
                  "p_olumsuz": proba[:, 0].round(5), "p_notr": proba[:, 1].round(5), "p_olumlu": proba[:, 2].round(5),
                  "reliability": reliability.round(5)}).to_parquet(LOCAL_DIR / "test_predictions.parquet", index=False) \
        if _has_parquet() else pd.DataFrame({"review_id": test["review_id"], "true": y, "pred_final": pred,
                                             "pred_g091_010": lex_pred, "p_olumsuz": proba[:, 0].round(5),
                                             "p_notr": proba[:, 1].round(5), "p_olumlu": proba[:, 2].round(5),
                                             "reliability": reliability.round(5)}).to_csv(LOCAL_DIR / "test_predictions.csv", index=False)

    val = registry["validation_metrics"]
    report = {
        "stage": "G10 bağımsız test değerlendirmesi",
        "protocol": {
            "frozen_model": registry["selected_model_id"],
            "registry_frozen_utc": registry["frozen_utc"],
            "artifact_hashes_verified": True,
            "split_fingerprint": split_check["assignment_fingerprint"],
            "test_records": len(test),
            "test_used_for": "Yalnızca nihai ölçüm. Seçim, eşik, kalibrasyon ve ön işleme kararlarında kullanılmadı.",
            "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": config.RANDOM_SEED, "unit": "text_group_id"},
        },
        "final_model": final,
        "secondary_references": references,
        "validation_vs_test": {
            k: {"validation": val[k] if k in val else None, "test": final[k]}
            for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall")
        } | {f"f1_{c}": {"validation": val["per_class"][c]["f1"], "test": final["per_class"][c]["f1"]} for c in CLASS_ORDER},
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for name, m in [(registry["selected_model_id"], final), *references.items()]:
        rows.append({"model": name, "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                     "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "macro_f1": m["macro_f1"], "macro_f1_ci95_low": m["bootstrap_ci95"]["macro_f1"][0],
                     "macro_f1_ci95_high": m["bootstrap_ci95"]["macro_f1"][1], "weighted_f1": m["weighted_f1"],
                     **{f"f1_{c}": m["per_class"][c]["f1"] for c in CLASS_ORDER}})
    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8", lineterminator="\n")
    make_figures(report)
    return report


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def make_figures(report: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentimenttr.visual_style import BRAND, apply_matplotlib_style, fmt_tr, save_figure, tr_ticks

    apply_matplotlib_style()
    final = report["final_model"]
    labels = list(CLASS_ORDER)

    # 1) Karışıklık matrisleri (sayı ve satır-normalize)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cm = np.array(final["confusion_matrix"]["values"])
    cmn = np.array(final["normalized_confusion_matrix"])
    for ax, data, title, fmt in ((axes[0], cm, "Sayılar", lambda v: f"{int(v):,}".replace(",", ".")),
                                 (axes[1], cmn, "Satıra göre oran (recall)", lambda v: fmt_tr(v * 100, 1) + "%")):
        shown = cmn  # renk her iki panelde de satır oranından gelir; sayı paneli yanıltıcı ölçek kullanmaz
        ax.imshow(shown, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#1757ac"]), vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Tahmin edilen sınıf")
        ax.set_ylabel("Gerçek sınıf (yıldızdan türetilmiş)")
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, fmt(data[i, j]), ha="center", va="center", fontsize=11,
                        color="#ffffff" if shown[i, j] > 0.55 else BRAND["ink"])
    fig.suptitle(f"Bağımsız test karışıklık matrisi — {report['protocol']['frozen_model']} (n = 15.946)",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "test_karisiklik_matrisi")

    # 2) Validation ve test: sınıf bazında F1 ve özet metrikler
    vt = report["validation_vs_test"]
    keys = ["accuracy", "macro_f1", "weighted_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu"]
    names = ["Accuracy", "Macro-F1", "Weighted-F1", "F1 Olumsuz", "F1 Nötr", "F1 Olumlu"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(keys))
    w = 0.38
    vals_v = [vt[k]["validation"] for k in keys]
    vals_t = [vt[k]["test"] for k in keys]
    ax.bar(x - w / 2 - 0.01, vals_v, w, color=BRAND["muted"], label="Validation", edgecolor="white", linewidth=1)
    ax.bar(x + w / 2 + 0.01, vals_t, w, color=BRAND["accent"], label="Bağımsız test", edgecolor="white", linewidth=1)
    for xi, (a, b) in enumerate(zip(vals_v, vals_t)):
        ax.text(xi - w / 2 - 0.01, a + 0.012, fmt_tr(a), ha="center", fontsize=8.5, color=BRAND["ink_secondary"])
        ax.text(xi + w / 2 + 0.01, b + 0.012, fmt_tr(b), ha="center", fontsize=8.5, color=BRAND["ink"])
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("Validation ve bağımsız test karşılaştırması")
    ax.legend(loc="upper left", ncol=2)
    tr_ticks(ax, "y")
    save_figure(fig, FIGURE_DIR / "validation_test_karsilastirma")

    # 3) Güvenilirlik diyagramı
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for key, color, label in (("bins_raw", BRAND["muted"], "Ham softmax en yüksek olasılık"),
                              ("bins_calibrated", BRAND["accent"], "Kalibre güvenilirlik (dev'de fit)")):
        bins = [b for b in final["reliability"][key] if b["n"] >= 30]
        ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o", markersize=6,
                color=color, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color=BRAND["ink_secondary"], linewidth=1, label="Mükemmel kalibrasyon")
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("Tahmini güven")
    ax.set_ylabel("Gerçekleşen doğruluk")
    ece = final["reliability"]
    ax.set_title(f"Güvenilirlik diyagramı (test)\nECE ham {fmt_tr(ece['ece_max_softmax'], 3)} · kalibre {fmt_tr(ece['ece_calibrated_reliability'], 3)}")
    ax.legend(loc="lower right")
    tr_ticks(ax)
    save_figure(fig, FIGURE_DIR / "test_guvenilirlik_diyagrami")

    # 4) Testte model karşılaştırması (Macro-F1 ve %95 GA)
    models = [(report["protocol"]["frozen_model"], final), *report["secondary_references"].items()]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (name, m) in enumerate(models[::-1]):
        lo, hi = m["bootstrap_ci95"]["macro_f1"]
        color = BRAND["accent"] if name == report["protocol"]["frozen_model"] else BRAND["muted"]
        ax.barh(i, m["macro_f1"], color=color, height=0.55)
        ax.plot([lo, hi], [i, i], color=BRAND["ink"], linewidth=1.5)
        ax.text(hi + 0.01, i, fmt_tr(m["macro_f1"]), va="center", fontsize=9.5)
    ax.set_yticks(range(len(models)), [n if n != "E00" else "E00 çoğunluk tabanı" for n, _ in models[::-1]])
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Macro-F1 (çizgi: %95 grup bootstrap aralığı)")
    ax.set_title("Bağımsız testte Macro-F1")
    ax.grid(axis="y", visible=False)
    tr_ticks(ax, "x")
    save_figure(fig, FIGURE_DIR / "test_model_karsilastirma")


def main() -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    report = run_final_evaluation()
    f = report["final_model"]
    print(json.dumps({k: f[k] for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                                         "weighted_f1", "bootstrap_ci95")}, ensure_ascii=False, indent=2))
    print({c: f["per_class"][c] for c in CLASS_ORDER})
    print(f["confusion_matrix"]["values"], f["reliability"]["ece_max_softmax"], f["reliability"]["ece_calibrated_reliability"],
          f["reliability"]["by_confidence_level"], f["inference"])
    for k, m in report["secondary_references"].items():
        print(k, m["macro_f1"], m["accuracy"], m["bootstrap_ci95"]["macro_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
