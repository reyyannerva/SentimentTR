"""G18 / K2 — Kelime ve karakter TF-IDF modellerinin, G00'da önceden planlanmış test karşılaştırması.

Bağlam: Bu karşılaştırma G00 §4'te ("en iyi kelime ve karakter modelleri test kümesinde bootstrap %95 güven aralığı
ve McNemar testiyle karşılaştırılır") tanımlanmıştı, ancak G10'da yapılmadı. Kullanıcının açık onayıyla, test
sonuçları (G10) görüldükten **sonra**, G08'de dondurulmuş modellerle **tek seferlik** olarak yapılır.

Koruma kuralları:
* Hiçbir model eğitilmez, ayarlanmaz veya seçilmez; G08 artefaktları yalnızca okunur.
* Test okunmadan önce: (1) bölme parmak izi, (2) artefakt özetleri ve zaman damgaları kayda alınır, (3) dondurulmuş
  modellerin validation sonuçlarının ``baseline_comparison.csv`` ile birebir eşleştiği doğrulanır.
* Çıktı zaten varsa test tekrar okunmaz (``--force`` yoktur).
* McNemar testi eşleştirilmiş **doğruluk** farkını sınar; Macro-F1 farkı için eşleştirilmiş grup bootstrap kullanılır.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER
from sentimenttr.final_selection import fast_f1
from sentimenttr.training import EXPECTED_ASSIGNMENT_FINGERPRINT, verify_frozen_split

G08_DIR = config.MODELS_DIR / "g08"
OUTPUT_JSON = config.METRICS_DIR / "k2_word_char_test.json"
OUTPUT_CSV = config.METRICS_DIR / "k2_word_char_test.csv"
PAIRS = [("E02", "E05", "birincil: en iyi kelime ve karakter modeli (validation'a göre), dengeli LR"),
         ("E01", "E04", "ikincil: standart LR"),
         ("E03", "E06", "ikincil: Multinomial NB")]
DESCRIPTIONS = {
    "E01": "Kelime TF-IDF + LR", "E02": "Kelime TF-IDF + dengeli LR", "E03": "Kelime TF-IDF + MNB",
    "E04": "Karakter TF-IDF + LR", "E05": "Karakter TF-IDF + dengeli LR", "E06": "Karakter TF-IDF + MNB",
}
BOOTSTRAP_REPS = 2000
LABEL_INDEX = {c: i for i, c in enumerate(CLASS_ORDER)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(path: Path) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime))


def predict_codes(experiment_id: str, texts: list[str]) -> np.ndarray:
    manifest = json.loads((G08_DIR / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["experiments"][experiment_id]
    vectorizer = joblib.load(G08_DIR / manifest["vectorizers"][entry["representation"]]["path"])
    model = joblib.load(G08_DIR / entry["model_path"])
    return np.array([LABEL_INDEX[p] for p in model.predict(vectorizer.transform(texts))])


def class_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = fast_f1(y, p)
    support = cm.sum(1)
    return {
        "accuracy": float(tp.sum() / len(y)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "balanced_accuracy": float(recall.mean()),
        "per_class": {c: {"precision": round(float(precision[i]), 6), "recall": round(float(recall[i]), 6),
                          "f1": round(float(f1[i]), 6), "support": int(support[i])} for i, c in enumerate(CLASS_ORDER)},
        "confusion_matrix": {"labels": CLASS_ORDER, "rows": "gerçek", "columns": "tahmin", "values": cm.tolist()},
    }


def mcnemar(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Eşleştirilmiş doğruluk karşılaştırması. b10: yalnız A doğru, b01: yalnız B doğru. Kesin iki yanlı binom p."""
    from scipy.stats import binom, chi2

    ca, cb = a == y, b == y
    b10, b01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = b10 + b01
    p_exact = float(min(1.0, 2 * binom.cdf(min(b10, b01), n, 0.5))) if n else 1.0
    stat = (abs(b10 - b01) - 1) ** 2 / n if n else 0.0
    return {"only_a_correct": b10, "only_b_correct": b01, "discordant": n,
            "p_exact_binomial": p_exact, "chi2_continuity": round(stat, 4), "p_chi2": float(chi2.sf(stat, 1)),
            "odds_ratio_discordant": round(b10 / b01, 4) if b01 else None,
            "accuracy_difference": round(float(ca.mean() - cb.mean()), 6)}


def paired_bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, groups: np.ndarray,
                     reps: int = BOOTSTRAP_REPS, seed: int = config.RANDOM_SEED) -> dict[str, Any]:
    """`text_group_id` düzeyinde eşleştirilmiş bootstrap: A−B farkları için %95 yüzdelik aralıklar."""
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(inverse.max() + 2))
    members = [order[bounds[g]:bounds[g + 1]] for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    diffs = {k: np.empty(reps) for k in ["macro_f1", "accuracy", *[f"f1_{c}" for c in CLASS_ORDER]]}
    for r in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        fa, fb = fast_f1(y[idx], a[idx]), fast_f1(y[idx], b[idx])
        diffs["macro_f1"][r] = fa.mean() - fb.mean()
        diffs["accuracy"][r] = (a[idx] == y[idx]).mean() - (b[idx] == y[idx]).mean()
        for i, c in enumerate(CLASS_ORDER):
            diffs[f"f1_{c}"][r] = fa[i] - fb[i]
    return {k: {"mean": round(float(v.mean()), 5), "ci95": [round(float(np.percentile(v, 2.5)), 5),
                                                             round(float(np.percentile(v, 97.5)), 5)],
                "share_a_better": round(float((v > 0).mean()), 4)} for k, v in diffs.items()}


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def run(progress=print) -> dict[str, Any]:
    if OUTPUT_JSON.exists():
        raise FileExistsError("K2 sonucu zaten var; test tekrar okunmaz.")
    connection = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    split_check = verify_frozen_split(connection, EXPECTED_ASSIGNMENT_FINGERPRINT)
    ids = sorted({e for pair in PAIRS for e in pair[:2]})
    manifest = json.loads((G08_DIR / "manifest.json").read_text(encoding="utf-8"))
    files = {"manifest.json": G08_DIR / "manifest.json",
             **{f"vectorizers/{k}": G08_DIR / v["path"] for k, v in manifest["vectorizers"].items()},
             **{e: G08_DIR / manifest["experiments"][e]["model_path"] for e in ids}}
    provenance = {k: {"sha256": _sha256(p), "modified": _iso(p), "bytes": p.stat().st_size} for k, p in files.items()}
    first_test_access = _iso(config.ARTIFACTS_DIR / "evaluation" / "g10" / "test_logits_final.npy")
    latest_model = max(v["modified"] for v in provenance.values())
    if latest_model >= first_test_access:
        raise RuntimeError("G08 artefaktları ilk test erişiminden sonra değişmiş; karşılaştırma yapılmaz.")

    # 1) Dondurulmuşluk denetimi: validation sonuçları kayıtlı G08 değerleriyle eşleşmeli.
    val = pd.read_sql_query("SELECT clean_text, sentiment_label FROM gold_text_model_input WHERE split = 'validation' "
                            "ORDER BY review_id", connection)
    y_val = val["sentiment_label"].map(LABEL_INDEX).to_numpy()
    recorded = pd.read_csv(config.METRICS_DIR / "baseline_comparison.csv").set_index("experiment_id")
    validation = {}
    for e in ids:
        m = class_metrics(y_val, predict_codes(e, val["clean_text"].tolist()))
        validation[e] = {"accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4)}
        if abs(m["macro_f1"] - recorded.loc[e, "macro_f1"]) > 5e-4 or abs(m["accuracy"] - recorded.loc[e, "accuracy"]) > 5e-4:
            raise RuntimeError(f"{e}: validation sonucu kayıtlı G08 değeriyle eşleşmiyor; artefakt değişmiş olabilir.")
    progress("Validation yeniden üretimi kayıtlı G08 değerleriyle eşleşti; test okunuyor (tek seferlik).")

    # 2) Tek seferlik test değerlendirmesi.
    test = pd.read_sql_query("SELECT review_id, clean_text, sentiment_label, text_group_id FROM gold_text_model_input "
                             "WHERE split = 'test' ORDER BY review_id", connection)
    y = test["sentiment_label"].map(LABEL_INDEX).to_numpy()
    groups = test["text_group_id"].to_numpy()
    preds = {e: predict_codes(e, test["clean_text"].tolist()) for e in ids}
    models = {e: {"description": DESCRIPTIONS[e], **class_metrics(y, preds[e])} for e in ids}
    comparisons = []
    for a, b, role in PAIRS:
        comparisons.append({"word": a, "char": b, "role": role, "mcnemar": mcnemar(y, preds[a], preds[b]),
                            "bootstrap_word_minus_char": paired_bootstrap(y, preds[a], preds[b], groups)})
    adjusted = holm([c["mcnemar"]["p_exact_binomial"] for c in comparisons])
    for c, p in zip(comparisons, adjusted):
        c["mcnemar"]["p_holm"] = float(f"{p:.6g}")
    report = {
        "stage": "G18 / K2 — önceden planlanmış kelime–karakter TF-IDF test karşılaştırması",
        "protocol": {
            "planned_in": "docs/g00_uygulama_plani.md §4",
            "performed_after_original_test_exposure": True,
            "first_test_access_g10": first_test_access,
            "latest_g08_artifact_modified": latest_model,
            "user_authorized": "2026-12-12 (G17–G29 talimatı)",
            "test_used_for": "Yalnızca raporlama; hiçbir model seçimi, ayarı veya kararı bu sonuca dayanmaz.",
            "split_check": split_check,
            "validation_reproduction": validation,
            "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": config.RANDOM_SEED, "unit": "text_group_id", "interval": "yüzdelik %95"},
            "mcnemar_note": "McNemar eşleştirilmiş doğruluk farkını sınar; Macro-F1 için değil. Holm düzeltmesi 3 karşılaştırma üzerinde.",
        },
        "artifact_provenance": provenance,
        "test_records": int(len(test)),
        "models": models,
        "comparisons": comparisons,
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [{"deney": e, "açıklama": DESCRIPTIONS[e], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
             "weighted_f1": m["weighted_f1"], "balanced_accuracy": m["balanced_accuracy"],
             **{f"f1_{c}": m["per_class"][c]["f1"] for c in CLASS_ORDER}} for e, m in models.items()]
    pd.DataFrame(rows).round(6).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    return report


def main() -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    report = run()
    for c in report["comparisons"]:
        bs = c["bootstrap_word_minus_char"]["macro_f1"]
        print(c["word"], "vs", c["char"], "| ΔMacro-F1", bs["mean"], bs["ci95"], "| McNemar p", c["mcnemar"]["p_exact_binomial"],
              "Holm", c["mcnemar"]["p_holm"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
