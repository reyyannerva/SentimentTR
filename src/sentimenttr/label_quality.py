"""G19 — Etiket kalitesi: grup-ayrık OOF Confident Learning ve yakın tekrar denetimi (yalnızca train bölümü).

* OOF olasılıkları: train bölümünde 5 katlı StratifiedGroupKFold (`text_group_id`), kelime 1–2 + karakter 3–5 TF-IDF
  ve sınıf ağırlıklı lojistik regresyon. Validation ve test kullanılmaz.
* Confident Learning (Northcutt vd., 2021): sınıf eşiği t_j = etiketi j olan örneklerde p_j ortalaması. Bir örnek,
  verilen etiketinden farklı bir j sınıfı için p_j ≥ t_j ise (en yüksek böyle j) "güvenle başka sınıf" sayılır.
  Sonuç **şüphe işaretidir**, etiket değiştirilmez ve örnek silinmez.
* Yakın tekrar: Türkçe karakter katlama, harf tekrarlarını sadeleştirme ve alfasayısal olmayanları atma sonrası
  anahtar; aynı anahtarın farklı bölümlerde görülme sayısı raporlanır (sızıntı riski denetimi).
* Satır düzeyi bayraklar yalnızca yerel ``artifacts/evaluation/g19/oof_etiket_bayraklari.parquet`` (metinsiz);
  depoya yalnızca toplu özet yazılır.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config

CLASS_ORDER = ["Olumsuz", "Nötr", "Olumlu"]
OUTPUT_JSON = config.METRICS_DIR / "g19_etiket_kalitesi.json"
LOCAL_FLAGS = config.ARTIFACTS_DIR / "evaluation" / "g19" / "oof_etiket_bayraklari.parquet"
FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
POSITIVE_CUES = re.compile(r"\b(çok güzel|harika|mükemmel|süper|bayıldım|tavsiye ederim|çok memnun|kaliteli)\b")
NEGATIVE_CUES = re.compile(r"\b(berbat|rezalet|kötü|iade|bozuk|bozuldu|kırık|pişman|tavsiye etmem|memnun değil)\b")
SERVICE_CUES = re.compile(r"\b(kargo|paket|teslimat|satıcı|mağaza|geç geldi|kurye)\w*")


def near_duplicate_key(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).lower().translate(FOLD)
    folded = re.sub(r"(.)\1{2,}", r"\1", folded)
    return re.sub(r"[^a-z0-9]+", "", folded)


def confident_learning(labels: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(eşikler, güvenli ortak matris [verilen × tahmini gerçek], örnek bazında 'güvenle başka sınıf' indeksi veya -1)."""
    k = proba.shape[1]
    thresholds = np.array([proba[labels == j, j].mean() for j in range(k)])
    above = proba >= thresholds
    masked = np.where(above, proba, -np.inf)
    confident = np.where(above.any(1), masked.argmax(1), -1)
    joint = np.zeros((k, k), dtype=int)
    for given, true in zip(labels, confident):
        if true >= 0:
            joint[given, true] += 1
    flagged_class = np.where((confident >= 0) & (confident != labels), confident, -1)
    return thresholds, joint, flagged_class


def oof_probabilities(frame: pd.DataFrame, folds: int = 5, seed: int = config.RANDOM_SEED) -> np.ndarray:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    y = frame["label"].to_numpy()
    proba = np.zeros((len(frame), 3))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, hold_idx in splitter.split(frame, y, frame["text_group_id"]):
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=False)
        char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, lowercase=False)
        texts = frame["clean_text"]
        x_train = hstack([word.fit_transform(texts.iloc[train_idx]), char.fit_transform(texts.iloc[train_idx])]).tocsr()
        x_hold = hstack([word.transform(texts.iloc[hold_idx]), char.transform(texts.iloc[hold_idx])]).tocsr()
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
        model.fit(x_train, y[train_idx])
        proba[hold_idx] = model.predict_proba(x_hold)
    return proba


def run(progress=print) -> dict[str, Any]:
    started = time.time()
    connection = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    every = pd.read_sql_query("SELECT review_id, clean_text, review_rating, sentiment_label, text_group_id, split, "
                              "has_sentiment_conflict FROM silver_reviews", connection)
    # --- yakın tekrar denetimi (yalnızca anahtar sayımı; metin yazılmaz)
    every["nd_key"] = every["clean_text"].map(near_duplicate_key)
    spread = every.groupby("nd_key")["split"].nunique()
    cross_keys = spread[spread > 1].index
    cross = every[every["nd_key"].isin(cross_keys)]
    exact_cross = every.groupby("text_group_id")["split"].nunique().gt(1).sum()
    near_dup = {
        "exact_text_groups_crossing_splits": int(exact_cross),
        "near_duplicate_keys_crossing_splits": int(len(cross_keys)),
        "records_in_crossing_keys": {s: int(v) for s, v in cross["split"].value_counts().items()},
        "test_share_in_crossing_keys": round(float(cross["split"].eq("test").sum() / every["split"].eq("test").sum()), 4),
        "median_key_length_chars": float(cross["nd_key"].str.len().median()) if len(cross) else None,
        "note": "Kesin metin grupları bölümler arasında ayrık tutuldu. Yakın tekrarlar çoğunlukla kısa, kalıp ifadelerdir "
                "(ör. 'çok güzel'); bölme bunları G06 tanımı gereği ayırmaz. Etkisi aşağıdaki alt grup ölçümüyle raporlanır.",
    }
    # --- OOF Confident Learning (yalnızca train)
    train = every[every["split"] == "train"].reset_index(drop=True)
    train["label"] = train["sentiment_label"].map({c: i for i, c in enumerate(CLASS_ORDER)})
    progress(f"OOF olasılıkları hesaplanıyor ({len(train)} train kaydı, 5 kat)...")
    proba = oof_probabilities(train)
    labels = train["label"].to_numpy()
    thresholds, joint, flagged = confident_learning(labels, proba)
    train["flag_true"] = flagged
    train["is_flagged"] = flagged >= 0
    from sklearn.metrics import f1_score

    oof_macro = float(f1_score(labels, proba.argmax(1), average="macro"))
    per_class = {}
    for j, c in enumerate(CLASS_ORDER):
        part = train[train["label"] == j]
        fl = part[part["is_flagged"]]
        per_class[c] = {
            "records": int(len(part)),
            "flagged": int(len(fl)), "flagged_share": round(len(fl) / len(part), 4),
            "flagged_as": {CLASS_ORDER[k]: int((fl["flag_true"] == k).sum()) for k in range(3) if k != j},
            "flagged_share_in_conflict_groups": round(float(part.loc[part["has_sentiment_conflict"] == 1, "is_flagged"].mean()), 4)
            if (part["has_sentiment_conflict"] == 1).any() else None,
            "flagged_share_outside_conflict_groups": round(float(part.loc[part["has_sentiment_conflict"] == 0, "is_flagged"].mean()), 4),
            "by_star": {int(s): {"records": int(len(g)), "flagged_share": round(float(g["is_flagged"].mean()), 4)}
                        for s, g in part.groupby("review_rating")},
        }
    three = train[train["review_rating"] == 3]
    cues = {
        "three_star_records": int(len(three)),
        "three_star_with_positive_cue_only": int((three["clean_text"].str.contains(POSITIVE_CUES) & ~three["clean_text"].str.contains(NEGATIVE_CUES)).sum()),
        "three_star_with_negative_cue_only": int((three["clean_text"].str.contains(NEGATIVE_CUES) & ~three["clean_text"].str.contains(POSITIVE_CUES)).sum()),
        "three_star_with_both_cues": int((three["clean_text"].str.contains(POSITIVE_CUES) & three["clean_text"].str.contains(NEGATIVE_CUES)).sum()),
        "note": "Basit anahtar sözcük ipuçları; doğrulanmış duygu etiketi değildir, yalnızca belirsizliğin göstergesidir.",
    }
    service = train["clean_text"].str.contains(SERVICE_CUES)
    service_view = {
        "share_mentioning_service_terms": round(float(service.mean()), 4),
        "flagged_share_with_service_terms": round(float(train.loc[service, "is_flagged"].mean()), 4),
        "flagged_share_without_service_terms": round(float(train.loc[~service, "is_flagged"].mean()), 4),
        "negative_label_share_with_service_terms": round(float((train.loc[service, "label"] == 0).mean()), 4),
        "negative_label_share_without_service_terms": round(float((train.loc[~service, "label"] == 0).mean()), 4),
        "note": "Kargo/paket/satıcı terimleri anahtar sözcükle tespit edildi; bunların olumsuz bir hizmet görüşü olduğu doğrulanmadı.",
    }
    LOCAL_FLAGS.parent.mkdir(parents=True, exist_ok=True)
    out = train[["review_id", "review_rating", "sentiment_label", "is_flagged", "flag_true"]].copy()
    out[["p_olumsuz", "p_notr", "p_olumlu"]] = proba.round(4)
    out.to_parquet(LOCAL_FLAGS, index=False)
    report = {
        "stage": "G19 — etiket kalitesi (yalnızca train bölümü)",
        "method": {"oof": "5 katlı StratifiedGroupKFold (text_group_id), kelime(1–2)+karakter(3–5) TF-IDF, dengeli LR",
                   "confident_learning": "Northcutt vd. 2021; sınıf eşiği = kendi sınıfındaki ortalama olasılık",
                   "oof_macro_f1": round(oof_macro, 4),
                   "policy": "Etiketler değiştirilmedi, örnek silinmedi; bayraklar yalnızca şüphe ve insan doğrulaması önceliği içindir."},
        "thresholds": {c: round(float(t), 4) for c, t in zip(CLASS_ORDER, thresholds)},
        "confident_joint_rows_given_cols_estimated": {c: {d: int(joint[i, k]) for k, d in enumerate(CLASS_ORDER)} for i, c in enumerate(CLASS_ORDER)},
        "per_class": per_class,
        "three_star_cues": cues,
        "service_terms": service_view,
        "near_duplicates": near_dup,
        "limitations": [
            "Bayraklar zayıf bir modelin (OOF Macro-F1 yukarıda) görüşüdür; model hatası ile etiket hatasını ayırt edemez.",
            "Gerçek gürültü oranı ancak rastgele örneklemli insan etiketlemesiyle ölçülebilir.",
        ],
        "seconds": round(time.time() - started, 1),
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    report = run()
    print(json.dumps({k: report[k] for k in ("thresholds", "confident_joint_rows_given_cols_estimated")}, ensure_ascii=False))
    for c, v in report["per_class"].items():
        print(c, v["flagged"], v["flagged_share"], v["flagged_as"], "çelişki içi", v["flagged_share_in_conflict_groups"],
              "dışı", v["flagged_share_outside_conflict_groups"], {s: d["flagged_share"] for s, d in v["by_star"].items()})
    print(report["three_star_cues"], report["service_terms"], report["near_duplicates"], report["method"]["oof_macro_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
