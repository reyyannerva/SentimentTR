"""Veri merkezli araştırma (yalnızca eğitim/geliştirme bölümleri; test bölümü bu modüle hiç gelmez).

Girdi çerçevesi sütunları (G37 paketi): ``text`` (clean_lower görünümü), ``label_id`` (0 Olumsuz, 1 Nötr, 2 Olumlu),
``rating`` (1–5), ``group`` (aynı metin grubu kimliği), ``split``, ``dev_holdout``; isteğe bağlı ``product_key``,
``oof_p0..2`` / ``oof_flagged`` (G19 OOF sinyalleri).

**Heuristik uyarısı:** Bu modüldeki örüntü bayrakları (zıtlık, olumsuzlama, kararsızlık, ironi vb.) düzenli ifadelerle
yapılan *yaklaşık* tespitlerdir; insan etiketi değildir ve hiçbir kaydın etiketini değiştirmek için kullanılmaz.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

CLASSES = ["Olumsuz", "Nötr", "Olumlu"]
STAR_TO_CLASS = np.array([0, 0, 1, 2, 2])

# ----------------------------------------------------------------------------------------------- örüntüler
# Not: metin küçük harfli (clean_lower) varsayılır. Kalıplar Türkçe e-ticaret yorumlarındaki yaygın ifadelerden
# derlenmiştir; kapsayıcı değildir.
PATTERNS: dict[str, re.Pattern] = {
    "zitlik_baglaci": re.compile(r"\b(ama|fakat|ancak|lakin|yalnız|sadece|keşke|rağmen|ne var ki|gerçi|oysa)\b"),
    "olumsuzlama": re.compile(r"\b(değil|değildi|yok|hiç|asla|olmadı|olmuyor)\b|\w+(m[ıiuü]yor|ma[zd]ı?|me[zd]i?)\b"),
    "kararsizlik": re.compile(r"\b(idare eder|fena değil|eh işte|şöyle böyle|vasat|ortalama|orta|normal|"
                              r"emin değilim|bilemedim|kararsız|şimdilik|zamanla göreceğiz|göreceğiz|bakalım)\b"),
    "beklenti_karsilastirma": re.compile(r"(beklenti|beklediğim|umduğum|sandığım|zannettiğim|fiyatına göre|"
                                         r"fiyatına değer|fiyat performans|daha iyi olabilirdi|olmasını isterdim)"),
    "olumlu_ipucu": re.compile(r"\b(güzel|harika|mükemmel|süper|beğendim|memnun|kaliteli|teşekkür|tavsiye ederim|"
                               r"bayıldım|şahane|kusursuz)\w*"),
    "olumsuz_ipucu": re.compile(r"\b(kötü|berbat|rezalet|iade|bozuk|kırık|pişman|beğenmedim|sorun|tavsiye etmem|"
                                r"defolu|yırtık|sahte)\w*"),
    "kargo_hizmet": re.compile(r"\b(kargo|paket|teslimat|satıcı|mağaza|kurye|geç geldi|hızlı geldi)\w*"),
    "urun_ozellik": re.compile(r"\b(kumaş|beden|kalıp|renk|ürün|kalite|malzeme|boyut|numara|dikiş|şarj|ses|koku)\w*"),
    "emoji": re.compile("[\U0001F300-\U0001FAFF☀-➿]"),
    "uzatma": re.compile(r"([a-zçğıöşü])\1{2,}"),
    "ironi_isareti": re.compile(r"\(!\)|\btebrikler\b.*\b(iade|kötü|berbat|rezalet)|\b(çok güzel|harika)\b[^.]{0,20}(!{2,}|\?)"),
}


def pattern_flags(texts: pd.Series) -> pd.DataFrame:
    import warnings

    texts = texts.fillna("").astype(str)
    with warnings.catch_warnings():               # yakalama grupları yalnız eşleşme için; uyarı anlamsız
        warnings.simplefilter("ignore", UserWarning)
        flags = {name: texts.str.contains(p) for name, p in PATTERNS.items()}
    words = texts.str.split().str.len().fillna(0)
    flags["cok_kisa_3_kelime"] = words <= 3
    flags["karisik_kutup"] = flags["olumlu_ipucu"] & flags["olumsuz_ipucu"]
    flags["iki_yonlu_degerlendirme"] = flags["kargo_hizmet"] & flags["urun_ozellik"]
    flags["turkce_karakter_yok"] = ~texts.str.contains(r"[çğıöşü]") & (words >= 4)     # yazım/klavye kaynaklı yaklaşık
    return pd.DataFrame(flags)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def pattern_prevalence(frame: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Her örüntünün sınıf bazında yaygınlığı (%95 Wilson GA) ve Nötr 'kaldıracı' (lift):

    lift = P(Nötr | örüntü) / P(Nötr). >1, örüntünün Nötr kayıtlarda daha sık olduğunu gösterir (nedensellik değil).
    """
    flags = pattern_flags(frame[text_col])
    y = frame["label_id"].to_numpy()
    base_neutral = (y == 1).mean()
    rows = []
    for name in flags.columns:
        f = flags[name].to_numpy()
        row = {"oruntu": name, "kayit": int(f.sum()), "pay": round(f.mean(), 4)}
        for c, cname in enumerate(CLASSES):
            n_c = int((y == c).sum())
            k = int((f & (y == c)).sum())
            row[f"{cname}_pay"] = round(k / max(1, n_c), 4)
            row[f"{cname}_ga95"] = wilson(k, n_c)
        row["notr_lift"] = round(((y[f] == 1).mean() / base_neutral) if f.any() else float("nan"), 3)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("notr_lift", ascending=False).reset_index(drop=True)


def star_text_mismatch(frame: pd.DataFrame, text_col: str = "text") -> dict[str, Any]:
    """Yalnızca olumlu ipucu içeren ama 1–2★, yalnızca olumsuz ipucu içeren ama 4–5★ kayıtlar (yaklaşık uyumsuzluk)."""
    flags = pattern_flags(frame[text_col])
    pos_only = flags["olumlu_ipucu"] & ~flags["olumsuz_ipucu"] & ~flags["olumsuzlama"]
    neg_only = flags["olumsuz_ipucu"] & ~flags["olumlu_ipucu"]
    r = frame["rating"].to_numpy()
    return {"olumlu_ipucu_ama_1_2_yildiz": int((pos_only & (r <= 2)).sum()),
            "olumsuz_ipucu_ama_4_5_yildiz": int((neg_only & (r >= 4)).sum()),
            "olumlu_ipucu_3_yildiz": int((pos_only & (r == 3)).sum()),
            "kayit": int(len(frame)),
            "not": "Sözlük tabanlı yaklaşık tespit; insan doğrulaması değildir."}


# ----------------------------------------------------------------------------------------------- dağılımlar


def distribution_tables(parts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Bölüm bazında sınıf ve yıldız dağılımları."""
    cls = pd.DataFrame({k: np.bincount(v["label_id"], minlength=3) for k, v in parts.items()}, index=CLASSES)
    stars = pd.DataFrame({k: np.bincount(v["rating"] - 1, minlength=5) for k, v in parts.items()},
                         index=[f"{s}★" for s in range(1, 6)])
    return {"sinif": cls, "sinif_oran": (cls / cls.sum()).round(4), "yildiz": stars,
            "yildiz_oran": (stars / stars.sum()).round(4)}


def imbalance_summary(labels: np.ndarray) -> dict[str, Any]:
    counts = np.bincount(labels, minlength=3)
    return {"counts": counts.tolist(), "share": np.round(counts / counts.sum(), 4).tolist(),
            "imbalance_ratio_max_min": round(counts.max() / counts.min(), 2),
            "effective_classes_entropy": round(float(np.exp(-(counts / counts.sum() * np.log(counts / counts.sum())).sum())), 3)}


def length_table(frame: pd.DataFrame, text_col: str = "text", token_lengths: np.ndarray | None = None) -> pd.DataFrame:
    words = frame[text_col].str.split().str.len()
    chars = frame[text_col].str.len()
    out = []
    for c, name in enumerate(CLASSES):
        m = frame["label_id"].to_numpy() == c
        row = {"sinif": name, "kayit": int(m.sum()),
               "kelime_medyan": float(np.median(words[m])), "kelime_p90": float(np.percentile(words[m], 90)),
               "karakter_medyan": float(np.median(chars[m])), "karakter_ortalama": round(float(chars[m].mean()), 1)}
        if token_lengths is not None:
            t = token_lengths[m]
            row.update({"token_medyan": float(np.median(t)), "token_p95": float(np.percentile(t, 95)),
                        "token_p99": float(np.percentile(t, 99)), "token_max": int(t.max()),
                        "kesilme_72": round(float((t > 72).mean()), 4), "kesilme_128": round(float((t > 128).mean()), 4)})
        out.append(row)
    return pd.DataFrame(out)


def product_summary(frame: pd.DataFrame) -> dict[str, Any]:
    if "product_key" not in frame:
        return {"available": False}
    per = frame.groupby("product_key").size()
    neutral_share = frame.groupby("product_key")["label_id"].apply(lambda s: (s == 1).mean())
    return {"available": True, "products": int(per.size), "reviews_per_product_median": float(per.median()),
            "reviews_per_product_p90": float(per.quantile(0.9)), "reviews_per_product_max": int(per.max()),
            "top10_product_share": round(float(per.nlargest(10).sum() / per.sum()), 4),
            "products_with_any_neutral": int((neutral_share > 0).sum()),
            "neutral_share_by_product_p90": round(float(neutral_share.quantile(0.9)), 4)}


# ----------------------------------------------------------------------------------------------- tekrar ve gürültü


def group_label_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Metin grubu başına: kayıt sayısı, yıldız/duygu dağılımı, entropi, çelişki bayrakları."""
    g = frame.groupby("group")
    star_counts = np.stack([g["rating"].apply(lambda s, k=k: int((s == k).sum())).to_numpy() for k in range(1, 6)], 1)
    cls_counts = np.stack([star_counts[:, 0] + star_counts[:, 1], star_counts[:, 2], star_counts[:, 3] + star_counts[:, 4]], 1)
    n = star_counts.sum(1)
    p = cls_counts / n[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    table = pd.DataFrame({"group": list(g.groups.keys()), "n": n, "entropy_bits": ent,
                          "star_conflict": (star_counts > 0).sum(1) > 1, "sentiment_conflict": (cls_counts > 0).sum(1) > 1})
    for k in range(5):
        table[f"s{k + 1}"] = star_counts[:, k]
    for c in range(3):
        table[f"c{c}"] = cls_counts[:, c]
    return table


def conflict_summary(frame: pd.DataFrame) -> dict[str, Any]:
    t = group_label_table(frame)
    multi = t[t["n"] > 1]
    rec_conf = frame["group"].isin(t.loc[t["sentiment_conflict"], "group"])
    rec_star = frame["group"].isin(t.loc[t["star_conflict"], "group"])
    y = frame["label_id"].to_numpy()
    ent_rec = frame["group"].map(t.set_index("group")["entropy_bits"]).to_numpy()
    return {
        "records": int(len(frame)), "groups": int(len(t)), "multi_record_groups": int(len(multi)),
        "records_in_multi_record_groups": int(multi["n"].sum()),
        "unique_text_share": round(len(t) / len(frame), 4),
        "star_conflict_groups": int(t["star_conflict"].sum()), "star_conflict_records": int(rec_star.sum()),
        "sentiment_conflict_groups": int(t["sentiment_conflict"].sum()),
        "sentiment_conflict_records": int(rec_conf.sum()),
        "sentiment_conflict_rate_by_class": {c: round(float(rec_conf[y == i].mean()), 4) for i, c in enumerate(CLASSES)},
        "mean_entropy_bits_by_class": {c: round(float(ent_rec[y == i].mean()), 4) for i, c in enumerate(CLASSES)},
        "largest_group": int(t["n"].max()),
        "conflict_types": _conflict_types(t),
    }


def _conflict_types(t: pd.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, r in t[t["sentiment_conflict"]].iterrows():
        key = "–".join(c for i, c in enumerate(CLASSES) if r[f"c{i}"] > 0)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def irreducible_error_floor(frame: pd.DataFrame) -> dict[str, Any]:
    """Yalnız metne bakan bir modelin aynı gruptaki tüm kayıtlara aynı tahmini vermesi gerekir. Grup çoğunluk
    sınıfını tahmin eden 'kâhin' bile azınlık kayıtlarını kaçırır → kaçınılmaz hata sayısı ve sınıf bazlı üst sınır."""
    t = group_label_table(frame)
    cls = t[["c0", "c1", "c2"]].to_numpy()
    unavoidable = cls.sum(1) - cls.max(1)
    recall_cap = {}
    for c, name in enumerate(CLASSES):
        majority_is_c = cls.argmax(1) == c
        recall_cap[name] = round(float(cls[majority_is_c, c].sum() / max(1, cls[:, c].sum())), 4)
    return {"unavoidable_errors": int(unavoidable.sum()), "share": round(float(unavoidable.sum() / cls.sum()), 5),
            "oracle_recall_upper_bound": recall_cap,
            "note": "Grup çoğunluk kâhini; eşitlikte ilk sınıf. Gerçek modeller bu sınırın altında kalır."}


def empirical_soft_targets(frame: pd.DataFrame, lam: float = 1.0, min_group: int = 2) -> np.ndarray:
    """Eğitim kümesindeki aynı metin grubunun **ampirik** duygu dağılımından yumuşak hedef.

    t_i = (1 − λ)·e_{y_i} + λ·d_{g(i)}, d_g = grup içi sınıf frekansı (kendi kaydı dahil). Tekil gruplarda t_i = e_{y_i}.
    Yalnızca verilen çerçevenin (fit) etiketlerini kullanır; dev/validation etiketleri hiçbir koşulda girmez
    (çağıran taraf yalnızca fit çerçevesini vermelidir; gruplar bölümler arasında ayrık olduğundan sızıntı yoktur).
    Özgün etiket ve kayıtlar değişmez; yalnızca kayıp hedefi yumuşar.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam [0, 1] aralığında olmalı")
    y = frame["label_id"].to_numpy()
    onehot = np.eye(3, dtype=np.float32)[y]
    grp = frame["group"].to_numpy()
    codes, inv = np.unique(grp, return_inverse=True)
    counts = np.zeros((len(codes), 3), dtype=np.float32)
    np.add.at(counts, inv, onehot)
    sizes = counts.sum(1)
    dist = counts / sizes[:, None]
    d = dist[inv]
    multi = (sizes[inv] >= min_group)[:, None]
    return np.where(multi, (1 - lam) * onehot + lam * d, onehot).astype(np.float32)


# ----------------------------------------------------------------------------------------------- güvenli öğrenme


def confident_learning(labels: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    """Northcutt vd. (JAIR 2021) — sınıf eşikleri t_j = mean(p_j | y = j); güvenli ortak matris C[verilen, tahmini].

    Dönüş: eşikler, ortak matris, şüpheli bayrağı (güvenle başka sınıfa atanan) ve 'öz-güven' (p_{y}) skoru.
    Bayrak bir *aday*dır: etiket değiştirilmez, kayıt silinmez.
    """
    labels = np.asarray(labels, dtype=int)
    k = proba.shape[1]
    thresholds = np.array([proba[labels == j, j].mean() for j in range(k)])
    above = proba >= thresholds
    masked = np.where(above, proba, -np.inf)
    confident = np.where(above.any(1), masked.argmax(1), -1)
    joint = np.zeros((k, k), dtype=int)
    for g, t in zip(labels, confident):
        if t >= 0:
            joint[g, t] += 1
    flagged = (confident >= 0) & (confident != labels)
    self_conf = proba[np.arange(len(labels)), labels]
    return {"thresholds": thresholds, "joint": joint, "flagged": flagged, "suggested": np.where(flagged, confident, -1),
            "self_confidence": self_conf,
            "flag_rate_by_class": {c: round(float(flagged[labels == i].mean()), 4) for i, c in enumerate(CLASSES)}}


def oof_classical(frame: pd.DataFrame, text_col: str = "text", folds: int = 5, seed: int = 42) -> np.ndarray:
    """Grup-ayrık, tabakalı K-katlı TF-IDF (kelime 1–2 + karakter 3–5) + dengeli LR OOF olasılıkları (G19 tarifi)."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    y = frame["label_id"].to_numpy()
    texts = frame[text_col].astype(str)
    proba = np.zeros((len(frame), 3))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, ho in splitter.split(texts, y, frame["group"]):
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=False)
        char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, lowercase=False)
        xt = hstack([word.fit_transform(texts.iloc[tr]), char.fit_transform(texts.iloc[tr])]).tocsr()
        xh = hstack([word.transform(texts.iloc[ho]), char.transform(texts.iloc[ho])]).tocsr()
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
        clf.fit(xt, y[tr])
        proba[ho] = clf.predict_proba(xh)
    return proba


def classical_fit_predict(fit: pd.DataFrame, others: dict[str, pd.DataFrame], text_col: str = "text",
                          seed: int = 42) -> dict[str, np.ndarray]:
    """Klasik–transformer füzyonu için fit üzerinde eğitilen TF-IDF + dengeli LR'nin dev/validation olasılıkları."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=False)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, lowercase=False)
    xt = hstack([word.fit_transform(fit[text_col]), char.fit_transform(fit[text_col])]).tocsr()
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(xt, fit["label_id"].to_numpy())
    return {k: clf.predict_proba(hstack([word.transform(v[text_col]), char.transform(v[text_col])]).tocsr())
            for k, v in others.items()}


# ----------------------------------------------------------------------------------------------- veri haritası


def cartography_regions(confidence: np.ndarray, variability: np.ndarray, labels: np.ndarray,
                        seen: np.ndarray | None = None, q: float = 0.25) -> pd.DataFrame:
    """Swayamdipta vd. (EMNLP 2020) veri haritası bölgeleri, **sınıf içi** yüzdeliklerle:

    * zor (hard-to-learn): güven ≤ sınıf içi q yüzdeliği ve değişkenlik ≤ medyan
    * belirsiz (ambiguous): değişkenlik ≥ sınıf içi 1 − q yüzdeliği
    * kolay: güven ≥ sınıf içi 1 − q yüzdeliği ve değişkenlik ≤ medyan
    Sınıf içi eşikler, azınlık sınıflarının (Nötr) toptan 'zor' sayılıp sistematik olarak bastırılmasını önler.
    """
    seen = np.ones(len(labels), bool) if seen is None else seen
    region = np.full(len(labels), "diğer", dtype=object)
    for c in range(3):
        m = (labels == c) & seen
        if m.sum() < 10:
            continue
        cf, vb = confidence[m], variability[m]
        lo, hi = np.quantile(cf, q), np.quantile(cf, 1 - q)
        vmed, vhi = np.median(vb), np.quantile(vb, 1 - q)
        r = np.full(m.sum(), "diğer", dtype=object)
        r[(cf >= hi) & (vb <= vmed)] = "kolay"
        r[vb >= vhi] = "belirsiz"
        r[(cf <= lo) & (vb <= vmed)] = "zor"
        region[m] = r
    region[~seen] = "görülmedi"
    return pd.DataFrame({"confidence": confidence, "variability": variability, "label_id": labels, "region": region})


def training_frames(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train = data[data["split"] == "train"].sort_values("sample_index")
    return {"fit": train[train["dev_holdout"] == 0].reset_index(drop=True),
            "dev": train[train["dev_holdout"] == 1].reset_index(drop=True),
            "val": data[data["split"] == "validation"].sort_values("sample_index").reset_index(drop=True)}


def research_report(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Yerelde ve Colab'da aynı biçimde üretilen özet (metin içermez)."""
    fit = frames["fit"]
    tables = distribution_tables(frames)
    return {
        "class_counts": tables["sinif"].to_dict(), "star_counts": tables["yildiz"].to_dict(),
        "imbalance_fit": imbalance_summary(fit["label_id"].to_numpy()),
        "conflicts_fit": conflict_summary(fit),
        "conflicts_val": conflict_summary(frames["val"]),
        "irreducible_fit": irreducible_error_floor(fit),
        "irreducible_val": irreducible_error_floor(frames["val"]),
        "patterns_fit": pattern_prevalence(fit).to_dict(orient="records"),
        "star_text_mismatch_fit": star_text_mismatch(fit),
        "lengths_fit": length_table(fit).to_dict(orient="records"),
        "products": product_summary(pd.concat([frames["fit"], frames["dev"]])),
        "soft_target_records_changed_fit": int((empirical_soft_targets(fit).max(1) < 1).sum()),
        "test_partition_accessed": False,
    }
