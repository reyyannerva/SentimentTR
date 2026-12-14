"""G30 / R7–M6 — Çelişkili (aynı normalize metin, farklı puan/etiket) kayıtların sapma analizi.

G00 planı, farklı sınıfa düşen yinelenen metinlerin modellemeden **çıkarılmasını** öngörüyordu. Uygulanan politika
(G04–G06) ise bu kayıtları **korur**, Silver'da ``has_rating_conflict`` / ``has_sentiment_conflict`` ile işaretler ve
aynı ``text_group_id`` grubunun tümünü tek bir bölüme atar (grup-ayrık ayrım). Bu modül bu sapmanın etkisini gerçek
veriyle ölçer:

* Çelişki gruplarının ve kayıtlarının sayısı (bölüm ve sınıf bazında).
* Grup içi puan sapması (aralık, standart sapma, grup medyanından mutlak sapma).
* Çelişki türleri (Olumlu–Nötr, Olumsuz–Nötr, Olumsuz–Olumlu, üçlü).
* G00 politikası uygulansaydı sınıf bazında kaybedilecek kayıtlar (karşı-olgusal; veri değiştirilmez).
* Aynı metne farklı etiket verildiği için **yalnızca metne bakan hiçbir modelin aşamayacağı** hata tabanı.
* T02'nin validation'daki çelişkili / çelişkisiz alt kümelerde başarısı (yalnızca kaydedilmiş logitlerden).

Hiçbir etiket, puan veya kayıt değiştirilmez; test bölümünde **model değerlendirmesi yapılmaz** (yalnızca G06'da zaten
raporlanmış betimsel sayımlar kullanılır). Çıktı: ``reports/metrics/g30_celiskili_kayitlar.json``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config

CLASS_ORDER = ["Olumsuz", "Nötr", "Olumlu"]
OUTPUT_JSON = config.METRICS_DIR / "g30_celiskili_kayitlar.json"
T02_VALIDATION_LOGITS = config.MODELS_DIR / "g092" / "T02" / "logits_validation.npy"
SPLITS = ["train", "validation", "test"]


def load_silver(path: Path = config.DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(path) as connection:
        return pd.read_sql_query(
            "SELECT review_id, clean_text, review_rating, sentiment_label, char_len, text_group_id, split, "
            "has_rating_conflict, has_sentiment_conflict FROM silver_reviews", connection)


def conflict_type(labels: set[str]) -> str:
    if len(labels) == 3:
        return "Olumsuz–Nötr–Olumlu"
    if labels == {"Olumlu", "Nötr"}:
        return "Nötr–Olumlu"
    if labels == {"Olumsuz", "Nötr"}:
        return "Olumsuz–Nötr"
    if labels == {"Olumsuz", "Olumlu"}:
        return "Olumsuz–Olumlu"
    return "tek etiket"


def group_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Her text_group_id için boyut, puan sapması ve etiket bileşimi."""
    grouped = frame.groupby("text_group_id")
    table = pd.DataFrame({
        "size": grouped.size(),
        "rating_min": grouped["review_rating"].min(),
        "rating_max": grouped["review_rating"].max(),
        "rating_std": grouped["review_rating"].std(ddof=0),
        "n_labels": grouped["sentiment_label"].nunique(),
        "majority_count": grouped["sentiment_label"].agg(lambda s: s.value_counts().iloc[0]),
        "split": grouped["split"].first(),
        "split_count": grouped["split"].nunique(),
        "mean_char_len": grouped["char_len"].mean(),
    })
    table["rating_range"] = table["rating_max"] - table["rating_min"]
    table["type"] = grouped["sentiment_label"].agg(lambda s: conflict_type(set(s)))
    return table


def irreducible_floor(frame: pd.DataFrame) -> dict[str, Any]:
    """Aynı metin → farklı etiket: yalnızca metne bakan bir model grup içinde en çok çoğunluk etiketini doğru bilir.

    Dönen değerler, metin-yalnız herhangi bir modelin bu kayıtlarda yapmak zorunda olduğu en az hata sayısıdır
    (grup içi en iyi sabit tahmin = çoğunluk etiketi). Sınıf bazında: çoğunluk dışı sınıfa ait kayıtlar zorunlu
    olarak yanlış sınıflanır (eşitlikte bir sınıf seçilir; en iyimser durumda bile en az biri yanlıştır).
    """
    conflicted = frame[frame["has_sentiment_conflict"] == 1]
    forced = {c: 0 for c in CLASS_ORDER}
    for _, part in conflicted.groupby("text_group_id"):
        counts = part["sentiment_label"].value_counts()
        majority = counts.index[0]
        for label, count in counts.items():
            if label != majority:
                forced[label] += int(count)
    totals = frame["sentiment_label"].value_counts()
    return {
        "forced_errors_total": int(sum(forced.values())),
        "forced_error_rate_overall": round(sum(forced.values()) / len(frame), 6),
        "max_achievable_accuracy": round(1 - sum(forced.values()) / len(frame), 6),
        "forced_errors_by_true_class": forced,
        "max_achievable_recall_by_class": {c: round(1 - forced[c] / int(totals.get(c, 0)), 6) if totals.get(c, 0) else None
                                           for c in CLASS_ORDER},
        "note": "Grup içi çoğunluk tahmini en iyi metin-yalnız stratejidir; gerçek modeller bu tavanın altında kalır.",
    }


def _partition_summary(frame: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"records": int(len(frame))}
    for flag in ("has_rating_conflict", "has_sentiment_conflict"):
        sub = frame[frame[flag] == 1]
        out[flag] = {
            "records": int(len(sub)),
            "groups": int(sub["text_group_id"].nunique()),
            "share_of_partition": round(len(sub) / len(frame), 6) if len(frame) else 0.0,
            "records_by_class": {c: int((sub["sentiment_label"] == c).sum()) for c in CLASS_ORDER},
        }
    counts = frame["sentiment_label"].value_counts()
    out["class_conflict_rate"] = {
        c: round(float(((frame["sentiment_label"] == c) & (frame["has_sentiment_conflict"] == 1)).sum()) / int(counts[c]), 6)
        for c in CLASS_ORDER if c in counts}
    return out


def counterfactual_g00(frame: pd.DataFrame) -> dict[str, Any]:
    """G00 politikası (duygu çelişkili tüm kayıtları modellemeden çıkar) uygulansaydı ne kaybedilirdi?"""
    out = {}
    for split in SPLITS + ["tümü"]:
        part = frame if split == "tümü" else frame[frame["split"] == split]
        removed = part[part["has_sentiment_conflict"] == 1]
        out[split] = {c: {"before": int((part["sentiment_label"] == c).sum()),
                          "removed": int((removed["sentiment_label"] == c).sum()),
                          "removed_pct": round(100 * (removed["sentiment_label"] == c).sum()
                                               / max(1, (part["sentiment_label"] == c).sum()), 3)}
                      for c in CLASS_ORDER}
    # Alternatif: grup çoğunluk etiketini koruyup azınlığı atmak (yine yalnızca karşı-olgusal)
    conflicted = frame[frame["has_sentiment_conflict"] == 1]
    minority_removed = {c: 0 for c in CLASS_ORDER}
    for _, part in conflicted.groupby("text_group_id"):
        counts = part["sentiment_label"].value_counts()
        for label, count in counts.iloc[1:].items():
            minority_removed[label] += int(count)
    return {"remove_all_conflicting": out, "keep_group_majority_remove_minority": minority_removed}


def model_on_conflicts(frame: pd.DataFrame, logits_path: Path = T02_VALIDATION_LOGITS) -> dict[str, Any] | None:
    """T02 validation logitleri (export sırası = review_id sırası) ile çelişkili/çelişkisiz alt küme başarısı."""
    if not logits_path.exists():
        return None
    from sklearn.metrics import f1_score

    val = frame[frame["split"] == "validation"].sort_values("review_id").reset_index(drop=True)
    logits = np.load(logits_path)
    if len(logits) != len(val):
        return {"error": "logit sayısı validation kayıt sayısıyla eşleşmiyor"}
    pred = logits.argmax(1)
    y = val["sentiment_label"].map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy()
    out = {}
    for name, mask in {"çelişkili": val["has_sentiment_conflict"].to_numpy() == 1,
                       "çelişkisiz": val["has_sentiment_conflict"].to_numpy() == 0,
                       "tümü": np.ones(len(val), bool)}.items():
        yt, yp = y[mask], pred[mask]
        f1s = f1_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)
        out[name] = {"records": int(mask.sum()), "accuracy": round(float((yt == yp).mean()), 6),
                     "macro_f1": round(float(f1s.mean()), 6),
                     "f1_by_class": {c: round(float(f1s[i]), 6) for i, c in enumerate(CLASS_ORDER)},
                     "support_by_class": {c: int((yt == i).sum()) for i, c in enumerate(CLASS_ORDER)}}
    # Nötr kayıtların ne kadarı çelişkili gruptan geliyor ve model bunlarda ne yapıyor?
    neutral = (y == 1)
    conflict = val["has_sentiment_conflict"].to_numpy() == 1
    out["neutral_recall_in_conflict_groups"] = round(float((pred[neutral & conflict] == 1).mean()), 6) if (neutral & conflict).any() else None
    out["neutral_recall_outside_conflict_groups"] = round(float((pred[neutral & ~conflict] == 1).mean()), 6)
    out["source"] = "artifacts/models/g092/T02/logits_validation.npy (yalnızca validation; test kullanılmadı)"
    return out


def short_templates(groups: pd.DataFrame, frame: pd.DataFrame, top: int = 8) -> list[dict[str, Any]]:
    """En büyük çelişki gruplarından en fazla 3 sözcüklü genel kalıplar (kişisel veri içermeyen kısa ifadeler)."""
    conflicted = groups[(groups["n_labels"] > 1)].sort_values("size", ascending=False)
    rows = []
    texts = frame.drop_duplicates("text_group_id").set_index("text_group_id")["clean_text"]
    for gid, row in conflicted.iterrows():
        text = texts[gid]
        if len(text.split()) > 3:
            continue
        labels = frame.loc[frame["text_group_id"] == gid, "sentiment_label"].value_counts()
        rows.append({"template": text, "records": int(row["size"]),
                     "label_counts": {c: int(labels.get(c, 0)) for c in CLASS_ORDER},
                     "rating_range": int(row["rating_range"]), "split": row["split"]})
        if len(rows) >= top:
            break
    return rows


def run(progress=print) -> dict[str, Any]:
    frame = load_silver()
    groups = group_table(frame)
    multi = groups[groups["size"] > 1]
    rating_conf = groups[groups["rating_range"] > 0]
    sent_conf = groups[groups["n_labels"] > 1]
    # Grup medyanından mutlak sapma (yalnızca puan çelişkili gruplarda)
    rc_records = frame[frame["text_group_id"].isin(rating_conf.index)]
    med = rc_records.groupby("text_group_id")["review_rating"].transform("median")
    abs_dev = (rc_records["review_rating"] - med).abs()
    report: dict[str, Any] = {
        "task": "G30 / R7–M6 çelişkili kayıt sapma analizi",
        "policy": {
            "g00_plan": "Farklı sınıfa düşen yinelenen metinler modellemeden çıkarılır (G00 §4).",
            "implemented": ("Çelişkili kayıtlar korunur, Silver'da bayraklanır; aynı text_group_id tek bölüme atanır "
                            "(StratifiedGroupKFold). Etiketler değiştirilmez."),
            "deviation": "Planlanan çıkarma uygulanmadı; yerine bayrak + grup-ayrık ayrım uygulandı.",
        },
        "silver_records": int(len(frame)),
        "text_groups": int(len(groups)),
        "multi_record_groups": int(len(multi)),
        "records_in_multi_record_groups": int(multi["size"].sum()),
        "groups_spanning_multiple_splits": int((groups["split_count"] > 1).sum()),
        "rating_conflict": {
            "groups": int(len(rating_conf)), "records": int(rating_conf["size"].sum()),
            "rating_range_distribution": {str(k): int(v) for k, v in rating_conf["rating_range"].value_counts().sort_index().items()},
            "mean_group_rating_std": round(float(rating_conf["rating_std"].mean()), 4),
            "mean_abs_deviation_from_group_median": round(float(abs_dev.mean()), 4),
            "records_deviating_2plus_stars_from_median": int((abs_dev >= 2).sum()),
            "mean_group_size": round(float(rating_conf["size"].mean()), 2),
            "median_group_size": float(rating_conf["size"].median()),
            "mean_char_len_conflict_groups": round(float(rating_conf["mean_char_len"].mean()), 2),
            "rating_conflict_without_sentiment_conflict_groups": int(((groups["rating_range"] > 0) & (groups["n_labels"] == 1)).sum()),
        },
        "sentiment_conflict": {
            "groups": int(len(sent_conf)), "records": int(sent_conf["size"].sum()),
            "by_type_groups": {k: int(v) for k, v in sent_conf["type"].value_counts().items()},
            "by_type_records": {k: int(v) for k, v in sent_conf.groupby("type")["size"].sum().items()},
            "mean_char_len": round(float(frame.loc[frame["has_sentiment_conflict"] == 1, "char_len"].mean()), 2),
            "mean_char_len_non_conflict": round(float(frame.loc[frame["has_sentiment_conflict"] == 0, "char_len"].mean()), 2),
            "largest_group_size": int(sent_conf["size"].max()),
            "share_records_in_top10_groups": round(float(sent_conf["size"].nlargest(10).sum() / sent_conf["size"].sum()), 4),
        },
        "partitions": {s: _partition_summary(frame[frame["split"] == s]) for s in SPLITS},
        "overall": _partition_summary(frame),
        "flag_consistency": {
            "silver_flag_vs_recomputed_sentiment_groups": int(frame.loc[frame["has_sentiment_conflict"] == 1, "text_group_id"].nunique()) == len(sent_conf),
            "silver_flag_vs_recomputed_rating_groups": int(frame.loc[frame["has_rating_conflict"] == 1, "text_group_id"].nunique()) == len(rating_conf),
        },
        "counterfactual_g00_policy": counterfactual_g00(frame),
        "irreducible_text_only_floor": {s: irreducible_floor(frame[frame["split"] == s]) for s in ["train", "validation"]},
        "t02_validation_by_conflict": model_on_conflicts(frame),
        "frequent_short_templates": short_templates(groups, frame),
        "labels_modified": False, "records_removed": False, "test_model_evaluation": False,
        "limitations": [
            "Yalnızca birebir aynı normalize metin (text_group_id) çelişkisi ölçülür; anlamca yakın tekrarlar G19'da ayrıca ele alındı.",
            "Çelişkinin kaynağı (kullanıcı hatası, ürün farkı, gerçek görüş farkı) metinden belirlenemez.",
            "Çoğunluk tabanı yalnızca birebir aynı metinler için kesindir; gerçek etiket gürültüsü daha yüksek olabilir.",
        ],
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(f"Yazıldı: {OUTPUT_JSON}")
    return report


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
