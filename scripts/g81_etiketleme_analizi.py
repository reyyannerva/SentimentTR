"""G81 — A60 insan doğrulama etiketlerinin bilimsel analizi (yalnız analiz; eğitim, etiket ekleme, test erişimi YOK).

Girdi (salt okunur):
    reports/manual_review/g64_kuyruk_A60_oncelikli.csv           kuyruk + gizli sütunlar (yıldız, OOF LR tahmini)
    reports/manual_review/g64_etiketler_A60_oncelikli_<ad>.csv   tek değerlendiricinin etiketleri
    artifacts/models/g092 (T02)                                  yalnız ÇIKARIM; SHA-256 yüklemede doğrulanır

Çıktılar:
    reports/final_evidence/g81_insan_dogrulamasi.json   tüm toplu sonuçlar (metin yok)
    reports/final_evidence/g81_uyum_ozeti.csv           karşılaştırma başına uyum / κ / Macro-F1
    reports/final_evidence/g81_sinif_metrikleri.csv     karşılaştırma başına sınıf P/R/F1
    reports/final_evidence/g81_karisiklik_matrisleri.csv
    reports/figures/final_g81/*.png                     300 dpi Türkçe grafikler
    reports/manual_review/g81_kayit_duzeyi.csv          kayıt düzeyi birleşik tablo (git dışı)
    reports/final_evidence/hata_analizi/g81_aciklayici_ornekler.md   maskelenmiş örnekler (git dışı: gerçek yorum metni)

Yöntem notları:
- Referans = değerlendiricinin "dilsel duygu" etiketi. Bu bir "altın etiket" değildir: tek değerlendirici, yapay zekâ
  (ChatGPT) danışmanlığı içerir (kullanıcı beyanı; hangi kayıtlarda danışıldığı kayıtlı değildir).
- A60 yıldız-tabakalıdır (5×12). "Ham" değerler örneklem içindir; "ağırlıklı" değerler her kaydı fit'in doğal yıldız
  payına göre ağırlıklandırır (yaklaşık; 5★ ağırlığı ≈3,9). Tüm veri setine doğrudan genelleme yapılmaz.
- A60 kayıtları fit bölümündendir; T02 fit üzerinde EĞİTİLDİ → T02 ile karşılaştırma örneklem-içi ve iyimserdir.
  Fold dışı (OOF) TF-IDF+LR tahmini (G63) eğitimde bu kaydı görmemiş bir modeldir ve ayrıca raporlanır.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

from sentimenttr import config
from sentimenttr.datacentric import insan as H

ROOT = config.PROJECT_ROOT
FE = ROOT / "reports" / "final_evidence"
FIG = ROOT / "reports" / "figures" / "final_g81"
PRIVATE = ROOT / "reports" / "manual_review" / "g81_kayit_duzeyi.csv"
EXAMPLES = FE / "hata_analizi" / "g81_aciklayici_ornekler.md"
CLASSES = ["Olumsuz", "Nötr", "Olumlu"]
QUEUE = "A60_oncelikli"
N_BOOT = 2000
SEED = 42

# ------------------------------------------------------------------------------------------------ yardımcılar


def sat_value(s: str) -> float:
    """'1 — çok memnuniyetsiz' → 1.0; 'Karar verilemiyor' → NaN."""
    m = re.match(r"^\s*([1-5])", str(s))
    return float(m.group(1)) if m else float("nan")


def sat_class(v: float) -> str | None:
    if np.isnan(v):
        return None
    return "Olumsuz" if v <= 2 else ("Nötr" if v == 3 else "Olumlu")


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, float(c - h)), 4), round(min(1.0, float(c + h)), 4)]


def star_weights(stars: np.ndarray, share: dict[int, float]) -> np.ndarray:
    """Örneklemdeki yıldız payını fit'in doğal payına taşıyan kayıt ağırlıkları (toplamı n)."""
    stars = np.asarray(stars)
    n = len(stars)
    w = np.array([share[int(s)] / ((stars == s).sum() / n) for s in stars], dtype=float)
    return w * n / w.sum()


def compare(ref, pred, stars, share, rng, labels=CLASSES, n_boot=N_BOOT) -> dict:
    """ref = insan (referans), pred = karşılaştırılan etiket kaynağı. Ham + doğal yıldız dağılımına ağırlıklı."""
    ref, pred, stars = np.asarray(ref, dtype=object), np.asarray(pred, dtype=object), np.asarray(stars)
    keep = np.array([r in labels and p in labels for r, p in zip(ref, pred)])
    ref, pred, stars = ref[keep], pred[keep], stars[keep]
    n = len(ref)
    w = star_weights(stars, share)
    agree = ref == pred
    out = {"n": int(n), "dışlanan": int((~keep).sum()),
           "uyum": round(float(agree.mean()), 4), "uyum_wilson95": wilson(int(agree.sum()), n),
           "cohen_kappa": round(float(cohen_kappa_score(ref, pred, labels=labels)), 4),
           "uyum_ağırlıklı": round(float(np.average(agree, weights=w)), 4),
           "cohen_kappa_ağırlıklı": round(float(cohen_kappa_score(ref, pred, labels=labels, sample_weight=w)), 4)}
    p, r, f, s = precision_recall_fscore_support(ref, pred, labels=labels, zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(ref, pred, labels=labels, zero_division=0, sample_weight=w)
    out["macro_f1"] = round(float(f.mean()), 4)
    out["macro_f1_ağırlıklı"] = round(float(fw.mean()), 4)
    out["sınıf"] = {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4),
                        "destek_insan": int(s[i]), "precision_ağırlıklı": round(float(pw[i]), 4),
                        "recall_ağırlıklı": round(float(rw[i]), 4), "f1_ağırlıklı": round(float(fw[i]), 4)}
                    for i, c in enumerate(labels)}
    out["karışıklık_matrisi"] = {"satır=insan, sütun=karşılaştırılan": labels,
                                 "değerler": confusion_matrix(ref, pred, labels=labels).tolist()}
    # yıldız-tabakalı bootstrap: κ ve uyum için %95 GA
    idx_by_star = {s_: np.where(stars == s_)[0] for s_ in np.unique(stars)}
    ks, ags, mf = [], [], []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_star.values()])
        ks.append(cohen_kappa_score(ref[b], pred[b], labels=labels))
        ags.append(float((ref[b] == pred[b]).mean()))
        mf.append(precision_recall_fscore_support(ref[b], pred[b], labels=labels, zero_division=0)[2].mean())
    q = lambda a: [round(float(np.nanpercentile(a, 2.5)), 4), round(float(np.nanpercentile(a, 97.5)), 4)]  # noqa: E731
    out["cohen_kappa_boot95"], out["uyum_boot95"], out["macro_f1_boot95"] = q(ks), q(ags), q(mf)
    return out


def landis_koch(k: float) -> str:
    return ("zayıf" if k < 0.21 else "orta-altı (fair)" if k < 0.41 else "orta" if k < 0.61 else
            "önemli (substantial)" if k < 0.81 else "neredeyse tam")


# ------------------------------------------------------------------------------------------------ veri


def load(annotator: str | None = None) -> pd.DataFrame:
    q = H.load_queue(QUEUE)
    files = sorted(H.QUEUE_DIR.glob(f"g64_etiketler_{QUEUE}_*.csv"))
    if annotator:
        files = [f for f in files if f.stem.endswith(f"_{annotator}")]
    if len(files) != 1:
        raise SystemExit(f"Tam olarak bir etiket dosyası bekleniyordu, bulunan: {[f.name for f in files]}")
    h = H.load_annotations(files[0])
    m = q.merge(h, on="review_id", how="left", suffixes=("", "_etiket"))
    m["sat"] = m["algilanan_memnuniyet"].map(sat_value)
    m["sat_sinif"] = m["sat"].map(sat_class)
    m.attrs["dosya"] = files[0].name
    return m


def validate(m: pd.DataFrame, h_file: str) -> dict:
    """Eksiksizlik, tekrar ve iç tutarlılık denetimleri (etiketler DEĞİŞTİRİLMEZ, yalnız raporlanır)."""
    raw = H.load_annotations(H.QUEUE_DIR / h_file)
    flags = ["karisik_duygu", "belirsiz", "yetersiz_bilgi", "ironi"]
    pos_words = re.compile(r"memnuniyet ifadesi|beğeni ifadesi|beğenme ifadesi", re.I)
    neg_words = re.compile(r"beğenmeme|şikâyet|memnun kalmamış", re.I)
    issues = []
    for _, r in m.iterrows():
        g = str(r["gerekce"])
        if r["dilsel_duygu"] == "Olumsuz" and pos_words.search(g) and not neg_words.search(g):
            issues.append({"sira": int(r["sira"]), "tür": "gerekçe etiketle çelişiyor (Olumsuz etiket, olumlu gerekçe)"})
        if r["dilsel_duygu"] == "Olumlu" and neg_words.search(g) and not re.search(r"beğen(miş|di)|memnun kalmış", g):
            issues.append({"sira": int(r["sira"]), "tür": "gerekçe etiketle çelişiyor (Olumlu etiket, olumsuz gerekçe)"})
        if "Hem beğeni hem şikâyet" in g and not int(r["karisik_duygu"]):
            issues.append({"sira": int(r["sira"]), "tür": "gerekçe karışık diyor, 'Karışık duygu' işaretsiz"})
        if not np.isnan(r["sat"]) and ((r["dilsel_duygu"] == "Olumsuz" and r["sat"] >= 4) or
                                       (r["dilsel_duygu"] == "Olumlu" and r["sat"] <= 2)):
            issues.append({"sira": int(r["sira"]), "tür": "dilsel duygu ile memnuniyet zıt yönde"})
    gcounts = raw["gerekce"].str.strip().value_counts()
    return {
        "etiket_dosyası": h_file, "kuyruk_kayıt": int(len(m)), "etiketli": int(m["dilsel_duygu"].ne("").sum()),
        "eksik": int(m["dilsel_duygu"].isna().sum() + m["dilsel_duygu"].eq("").sum()),
        "tekrarlı_review_id": int(raw["review_id"].duplicated().sum()),
        "kuyruk_dışı_review_id": int((~raw["review_id"].isin(m["review_id"])).sum()),
        "etiketleyen_sayısı": int(raw["etiketleyen"].nunique()),
        "geçersiz_duygu": int((~raw["dilsel_duygu"].isin(H.SENTIMENT)).sum()),
        "geçersiz_memnuniyet": int((~raw["algilanan_memnuniyet"].isin(H.SATISFACTION)).sum()),
        "geçersiz_güven": int((~raw["guven"].astype(int).between(1, 5)).sum()),
        "geçersiz_işaret": int(sum((~raw[f].astype(int).isin([0, 1])).sum() for f in flags)),
        "boş_gerekçe": int(raw["gerekce"].str.strip().eq("").sum()),
        "en_sık_gerekçe_kalıpları": {k: int(v) for k, v in gcounts.head(4).items()},
        "benzersiz_gerekçe_oranı": round(float(gcounts.size / len(raw)), 4),
        "zaman_aralığı": [str(raw["zaman"].min()), str(raw["zaman"].max())],
        "süre_dk_yaklaşık": round((pd.to_datetime(raw["zaman"]).max() - pd.to_datetime(raw["zaman"]).min()).total_seconds() / 60, 1),
        "iç_tutarlılık_uyarıları": issues,
        "not": "Uyarılar yalnızca raporlanır; etiketler değiştirilmedi. Nihai karar değerlendiricinindir.",
    }


def t02_predict(texts: list[str]) -> tuple[list[str], dict]:
    """Yalnız çıkarım. Uygulamanın güven sırasıyla yüklenir; T02 değilse durur."""
    from sentimenttr.app import services as S

    diag = S.load_active_model()
    a = diag.active
    if a is None or a.model_id != "G092-T02":
        raise SystemExit(f"T02 yüklenemedi: {diag.messages}")
    res = a.model.predict(texts)
    return [r["label"] for r in res], {"model_id": a.model_id, "güven": a.trust, "mesajlar": [m for _, m in diag.messages]}


# ------------------------------------------------------------------------------------------------ analiz


def analyse(m: pd.DataFrame, share: dict[int, float]) -> dict:
    rng = np.random.default_rng(SEED)
    star = m["_gizli_ozgun_yildiz"].astype(int).to_numpy()
    H_ = m["dilsel_duygu"].to_numpy()
    comps = {
        "yildiz_etiketi_vs_insan": m["_gizli_ozgun_etiket"],
        "T02_vs_insan": m["t02"],
        "OOF_TFIDF_LR_vs_insan": m["_gizli_model_tahmini"],
    }
    res = {k: compare(H_, v.to_numpy(), star, share, rng) for k, v in comps.items()}
    # referansı yıldız etiketi olan model karşılaştırmaları (bağlam için)
    res["T02_vs_yildiz_etiketi"] = compare(m["_gizli_ozgun_etiket"].to_numpy(), m["t02"].to_numpy(), star, share, rng)
    res["OOF_TFIDF_LR_vs_yildiz_etiketi"] = compare(m["_gizli_ozgun_etiket"].to_numpy(),
                                                     m["_gizli_model_tahmini"].to_numpy(), star, share, rng)
    # insan memnuniyet sınıfı (1–2/3/4–5) — görev tanımına daha yakın olan insan yargısı
    sc = m["sat_sinif"].fillna("—").to_numpy()
    res["yildiz_etiketi_vs_insan_memnuniyet_sinifi"] = compare(sc, m["_gizli_ozgun_etiket"].to_numpy(), star, share, rng)
    res["insan_dilsel_vs_insan_memnuniyet_sinifi"] = compare(sc, H_, star, share, rng)

    per_star = {}
    for s in range(1, 6):
        g = m[star == s]
        ag = g["dilsel_duygu"] == g["_gizli_ozgun_etiket"]
        per_star[f"{s}★"] = {
            "n": int(len(g)), "uyum": round(float(ag.mean()), 4), "wilson95": wilson(int(ag.sum()), len(g)),
            "insan_dilsel_dağılımı": {c: int((g["dilsel_duygu"] == c).sum()) for c in H.SENTIMENT if (g["dilsel_duygu"] == c).any()},
            "memnuniyet_dağılımı": {str(int(v)) if not np.isnan(v) else "Karar verilemiyor": int(c)
                                    for v, c in g["sat"].value_counts(dropna=False).sort_index().items()},
            "ortalama_memnuniyet": round(float(g["sat"].mean()), 3),
            "T02_insanla_uyum": round(float((g["t02"] == g["dilsel_duygu"]).mean()), 4),
            "OOF_LR_insanla_uyum": round(float((g["_gizli_model_tahmini"] == g["dilsel_duygu"]).mean()), 4),
            "doğal_pay_fit": round(share[s], 4),
        }

    # Nötr ayrıntısı
    neu_h, neu_s = m["dilsel_duygu"] == "Nötr", m["_gizli_ozgun_etiket"] == "Nötr"
    neutral = {
        "insan_Nötr": int(neu_h.sum()), "yıldız_Nötr(3★)": int(neu_s.sum()), "ikisi_de_Nötr": int((neu_h & neu_s).sum()),
        "insan_Nötr_kayıtların_yıldızı": {f"{int(k)}★": int(v) for k, v in m.loc[neu_h, "_gizli_ozgun_yildiz"].value_counts().sort_index().items()},
        "3★_kayıtlarda_insan_dilsel": {k: int(v) for k, v in m.loc[neu_s, "dilsel_duygu"].value_counts().items()},
        "insan_Nötr_kayıtlarda_karışık_payı": round(float(m.loc[neu_h, "karisik_duygu"].astype(int).mean()), 4),
        "3★_kayıtlarda_memnuniyet": {str(int(k)): int(v) for k, v in m.loc[neu_s, "sat"].value_counts().sort_index().items()},
        "insan_Nötr_kayıtlarda_T02": {k: int(v) for k, v in m.loc[neu_h, "t02"].value_counts().items()},
        "insan_Nötr_kayıtlarda_OOF_LR": {k: int(v) for k, v in m.loc[neu_h, "_gizli_model_tahmini"].value_counts().items()},
        "3★_kayıtlarda_T02": {k: int(v) for k, v in m.loc[neu_s, "t02"].value_counts().items()},
    }

    # işaretler ve güven
    flags = {"karisik_duygu": "Karışık duygu", "belirsiz": "Belirsiz", "yetersiz_bilgi": "Yetersiz bilgi", "ironi": "İroni"}
    mismatch = m["dilsel_duygu"] != m["_gizli_ozgun_etiket"]
    flag_tab = {}
    for c, name in flags.items():
        v = m[c].astype(int)
        flag_tab[name] = {"k": int(v.sum()), "n": int(len(v)), "oran": round(float(v.mean()), 4),
                          "wilson95": wilson(int(v.sum()), len(v)),
                          "uyuşmazlıkta_k": int(v[mismatch].sum()), "uyumda_k": int(v[~mismatch].sum()),
                          "yıldız_başına": {f"{s}★": int(v[star == s].sum()) for s in range(1, 6)}}
    conf = m["guven"].astype(int)
    conf_tab = {str(g): {"n": int((conf == g).sum()),
                         "yıldızla_uyum": round(float((~mismatch[conf == g]).mean()), 4) if (conf == g).any() else None}
                for g in range(1, 6)}
    conf_summary = {"ortalama_güven": round(float(conf.mean()), 3),
                    "uyumda_ortalama_güven": round(float(conf[~mismatch].mean()), 3),
                    "uyuşmazlıkta_ortalama_güven": round(float(conf[mismatch].mean()), 3),
                    "karışık_işaretli_ortalama_güven": round(float(conf[m["karisik_duygu"].astype(int) == 1].mean()), 3)}

    # uyuşmazlık nedenleri — saydam, kural tabanlı sınıflama (değerlendiricinin kendi işaret ve puanlarından)
    def reason(r) -> str:
        s, h = int(r["_gizli_ozgun_yildiz"]), r["dilsel_duygu"]
        if int(r["ironi"]):
            return "ironi"
        if int(r["belirsiz"]):
            return "belirsiz metin"
        if int(r["karisik_duygu"]):
            return "karışık duygu: baskın kutup ya da denge yıldız sınıfından farklı"
        if s == 3 and h in ("Olumsuz", "Olumlu"):
            return f"3★ ama metin tek yönlü {h.lower()}"
        if h == "Nötr":
            return "kısa/bilgi veren metin, açık duygu yok"
        return "diğer"
    mm = m[mismatch].copy()
    mm["neden"] = mm.apply(reason, axis=1)
    reasons = {k: int(v) for k, v in mm["neden"].value_counts().items()}
    m["uyusmazlik_nedeni"] = ""
    m.loc[mismatch, "uyusmazlik_nedeni"] = mm["neden"]

    # memnuniyet ↔ yıldız
    ok = m["sat"].notna()
    sv, st = m.loc[ok, "sat"].astype(int).to_numpy(), star[ok.to_numpy()]
    rho, pv = spearmanr(sv, st)
    wq = cohen_kappa_score(st, sv, weights="quadratic", labels=[1, 2, 3, 4, 5])
    rhos = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(sv), len(sv))
        rhos.append(spearmanr(sv[b], st[b])[0])
    satisfaction = {
        "n": int(ok.sum()), "Karar_verilemiyor": int((~ok).sum()),
        "spearman_rho": round(float(rho), 4), "spearman_p": float(f"{pv:.2e}"),
        "spearman_boot95": [round(float(np.nanpercentile(rhos, 2.5)), 4), round(float(np.nanpercentile(rhos, 97.5)), 4)],
        "karesel_ağırlıklı_kappa": round(float(wq), 4),
        "tam_eşleşme": round(float((sv == st).mean()), 4), "±1_içinde": round(float((abs(sv - st) <= 1).mean()), 4),
        "ortalama_mutlak_fark": round(float(abs(sv - st).mean()), 3),
        "ortalama_fark(insan−yıldız)": round(float((sv - st).mean()), 3),
        "çapraz_tablo(satır=yıldız, sütun=memnuniyet 1..5)": pd.crosstab(
            pd.Categorical(st, [1, 2, 3, 4, 5]), pd.Categorical(sv, [1, 2, 3, 4, 5]), dropna=False).values.tolist(),
    }

    # model hataları ↔ insan: model yıldız etiketinden ayrıldığında insan kimden yana?
    side = {}
    for name, col in (("T02", "t02"), ("OOF_TFIDF_LR", "_gizli_model_tahmini")):
        err = m[col] != m["_gizli_ozgun_etiket"]
        e = m[err]
        side[name] = {"modelin_yıldız_etiketinden_ayrıldığı": int(err.sum()),
                      "insan_modelle_aynı": int((e["dilsel_duygu"] == e[col]).sum()),
                      "insan_yıldız_etiketiyle_aynı": int((e["dilsel_duygu"] == e["_gizli_ozgun_etiket"]).sum()),
                      "insan_üçüncü_sınıf": int(((e["dilsel_duygu"] != e[col]) & (e["dilsel_duygu"] != e["_gizli_ozgun_etiket"])).sum())}
    return {"karşılaştırmalar": res, "yıldız_başına": per_star, "nötr_ayrıntısı": neutral, "işaretler": flag_tab,
            "güven_dağılımı": conf_tab, "güven_özeti": conf_summary, "uyuşmazlık_nedenleri(kural_tabanlı)": reasons,
            "memnuniyet_vs_yildiz": satisfaction, "model_ayrılmalarında_insan": side}


# ------------------------------------------------------------------------------------------------ çıktılar

LABEL_TR = {"yildiz_etiketi_vs_insan": "Yıldız etiketi ↔ insan (dilsel)", "T02_vs_insan": "T02 ↔ insan (dilsel)",
            "OOF_TFIDF_LR_vs_insan": "OOF TF-IDF+LR ↔ insan (dilsel)", "T02_vs_yildiz_etiketi": "T02 ↔ yıldız etiketi",
            "OOF_TFIDF_LR_vs_yildiz_etiketi": "OOF TF-IDF+LR ↔ yıldız etiketi",
            "yildiz_etiketi_vs_insan_memnuniyet_sinifi": "Yıldız etiketi ↔ insan memnuniyet sınıfı",
            "insan_dilsel_vs_insan_memnuniyet_sinifi": "İnsan dilsel ↔ insan memnuniyet sınıfı"}
REF = {"T02_vs_yildiz_etiketi": "yıldız etiketi", "OOF_TFIDF_LR_vs_yildiz_etiketi": "yıldız etiketi",
       "yildiz_etiketi_vs_insan_memnuniyet_sinifi": "insan memnuniyet sınıfı",
       "insan_dilsel_vs_insan_memnuniyet_sinifi": "insan memnuniyet sınıfı"}


def write_tables(R: dict) -> None:
    rows, cls, cms = [], [], []
    for k, v in R["karşılaştırmalar"].items():
        rows.append({"karşılaştırma": LABEL_TR[k], "referans": REF.get(k, "insan dilsel duygu"), "n": v["n"],
                     "uyum": v["uyum"], "uyum_wilson95": "; ".join(map(str, v["uyum_wilson95"])),
                     "cohen_kappa": v["cohen_kappa"], "kappa_boot95": "; ".join(map(str, v["cohen_kappa_boot95"])),
                     "macro_f1": v["macro_f1"], "macro_f1_boot95": "; ".join(map(str, v["macro_f1_boot95"])),
                     "uyum_ağırlıklı": v["uyum_ağırlıklı"], "kappa_ağırlıklı": v["cohen_kappa_ağırlıklı"],
                     "macro_f1_ağırlıklı": v["macro_f1_ağırlıklı"]})
        for c, s in v["sınıf"].items():
            cls.append({"karşılaştırma": LABEL_TR[k], "sınıf": c, **s})
        for i, c in enumerate(CLASSES):
            cms.append({"karşılaştırma": LABEL_TR[k], "referans_sınıf": c,
                        **{f"tahmin_{d}": v["karışıklık_matrisi"]["değerler"][i][j] for j, d in enumerate(CLASSES)}})
    pd.DataFrame(rows).to_csv(FE / "g81_uyum_ozeti.csv", index=False, encoding="utf-8")
    pd.DataFrame(cls).to_csv(FE / "g81_sinif_metrikleri.csv", index=False, encoding="utf-8")
    pd.DataFrame(cms).to_csv(FE / "g81_karisiklik_matrisleri.csv", index=False, encoding="utf-8")


def tr(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def figures(m: pd.DataFrame, R: dict, share: dict[int, float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentimenttr.visual_style import SENTIMENT_COLORS, apply_matplotlib_style

    from matplotlib.ticker import FuncFormatter

    apply_matplotlib_style()
    FIG.mkdir(parents=True, exist_ok=True)
    comma = FuncFormatter(lambda v, _: tr(v, 1))
    note = "A60: fit bölümü, yıldız-tabakalı 5×12; tek değerlendirici, YZ danışmanlı"

    # 1) karışıklık matrisleri
    keys = ["yildiz_etiketi_vs_insan", "T02_vs_insan", "OOF_TFIDF_LR_vs_insan"]
    titles = ["Yıldız etiketi", "T02 (örneklem-içi: fit'te eğitildi)", "OOF TF-IDF+LR (kaydı görmedi)"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, k, t in zip(axes, keys, titles):
        cm = np.array(R["karşılaştırmalar"][k]["karışıklık_matrisi"]["değerler"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "#1f2328")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel(t)
        v = R["karşılaştırmalar"][k]
        ax.set_title(f"uyum {tr(v['uyum'])} · κ {tr(v['cohen_kappa'])}", fontsize=10)
    axes[0].set_ylabel("İnsan dilsel duygu (referans)")
    fig.suptitle(f"İnsan etiketi ile karşılaştırma (n = 60) — {note}", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "karisiklik_matrisleri_insan.png", dpi=300)
    plt.close(fig)

    # 2) yıldız başına uyum (Wilson GA) + G63 CL işaret payı
    cl = json.loads((ROOT / "reports" / "data_centric_research" / "g63_etiket_kalitesi.json").read_text(encoding="utf-8"))
    flag = [cl["confident_learning"]["yıldız"][f"{s}★"]["bayrak_payı"] for s in range(1, 6)]
    ps = R["yıldız_başına"]
    dis = [1 - ps[f"{s}★"]["uyum"] for s in range(1, 6)]
    lo = [1 - ps[f"{s}★"]["wilson95"][1] for s in range(1, 6)]
    hi = [1 - ps[f"{s}★"]["wilson95"][0] for s in range(1, 6)]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - 0.2, dis, 0.4, color="#2370cd", label="İnsan ≠ yıldız etiketi (A60, n = 12/yıldız)",
           yerr=[np.array(dis) - lo, np.array(hi) - dis], capsize=4, ecolor="#1f2328")
    ax.bar(x + 0.2, flag, 0.4, color="#9dc8f7", label="G63 Confident Learning işaret payı (fit, OOF)")
    for i in range(5):
        ax.text(i - 0.2, hi[i] + 0.02, f"%{tr(100 * dis[i], 0)}", ha="center", fontsize=8)
        ax.text(i + 0.2, flag[i] + 0.02, f"%{tr(100 * flag[i], 0)}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{s} yıldız" for s in range(1, 6)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pay")
    ax.yaxis.set_major_formatter(comma)
    ax.set_title("Yıldız-metin uyuşmazlığı: insan doğrulaması ve otomatik işaret (hata çubuğu: Wilson %95 GA)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "yildiz_basina_uyusmazlik.png", dpi=300)
    plt.close(fig)

    # 3) memnuniyet ↔ yıldız ısı haritası
    ct = np.array(R["memnuniyet_vs_yildiz"]["çapraz_tablo(satır=yıldız, sütun=memnuniyet 1..5)"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(ct, cmap="Blues")
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            if ct[i, j]:
                ax.text(j, i, int(ct[i, j]), ha="center", va="center", color="white" if ct[i, j] > ct.max() * 0.6 else "#1f2328")
    ax.set_xticks(range(5), [str(i) for i in range(1, 6)])
    ax.set_yticks(range(5), [f"{i}★" .replace("★", " yıldız") for i in range(1, 6)])
    ax.set_xlabel("İnsan: algılanan memnuniyet (1–5)")
    ax.set_ylabel("Özgün yıldız puanı")
    s = R["memnuniyet_vs_yildiz"]
    ax.set_title(f"Spearman ρ = {tr(s['spearman_rho'])} · karesel κ = {tr(s['karesel_ağırlıklı_kappa'])} "
                 f"(n = {s['n']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "memnuniyet_yildiz_iliskisi.png", dpi=300)
    plt.close(fig)

    # 4) 3★ kayıtlarda insan dilsel duygu ve memnuniyet dağılımı + insan Nötr kayıtlarının yıldızı
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    d3 = R["nötr_ayrıntısı"]["3★_kayıtlarda_insan_dilsel"]
    a1.bar(CLASSES, [d3.get(c, 0) for c in CLASSES], color=[SENTIMENT_COLORS[c] for c in CLASSES])
    for i, c in enumerate(CLASSES):
        a1.text(i, d3.get(c, 0) + 0.1, d3.get(c, 0), ha="center")
    a1.set_title("3 yıldızlı 12 kayıtta insanın dilsel duygu etiketi", fontsize=10)
    a1.set_ylabel("Kayıt")
    dn = R["nötr_ayrıntısı"]["insan_Nötr_kayıtların_yıldızı"]
    a2.bar([f"{s} yıldız" for s in range(1, 6)], [dn.get(f"{s}★", 0) for s in range(1, 6)], color="#8b919a")
    for i, s in enumerate(range(1, 6)):
        a2.text(i, dn.get(f"{s}★", 0) + 0.1, dn.get(f"{s}★", 0), ha="center")
    a2.set_title(f"İnsanın Nötr dediği {R['nötr_ayrıntısı']['insan_Nötr']} kaydın özgün yıldızı", fontsize=10)
    from matplotlib.ticker import MaxNLocator

    for ax_ in (a1, a2):
        ax_.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax_.set_ylim(0, ax_.get_ylim()[1] * 1.15)
    fig.suptitle(note, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "notr_ayrintisi.png", dpi=300)
    plt.close(fig)

    # 5) işaretler ve güven
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    ft = R["işaretler"]
    names = list(ft)
    a1.bar(names, [ft[n]["uyumda_k"] for n in names], color="#9dc8f7", label="yıldızla uyumlu kayıtlarda")
    a1.bar(names, [ft[n]["uyuşmazlıkta_k"] for n in names], bottom=[ft[n]["uyumda_k"] for n in names],
           color="#2370cd", label="yıldızla uyuşmayan kayıtlarda")
    a1.set_ylabel("Kayıt")
    a1.set_title("Değerlendirici işaretleri (60 kayıtta)", fontsize=10)
    a1.legend(fontsize=8)
    gt = R["güven_dağılımı"]
    gs = [g for g in gt if gt[g]["n"]]
    a2.bar(gs, [gt[g]["n"] for g in gs], color="#6aabf1")
    for i, g in enumerate(gs):
        a2.text(i, gt[g]["n"] + 0.4, f"uyum %{tr(100 * gt[g]['yıldızla_uyum'], 0)}", ha="center", fontsize=8)
    a2.set_xlabel("Değerlendirici güveni (1–5)")
    a2.set_title("Güven dağılımı ve yıldızla uyum oranı", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "isaretler_ve_guven.png", dpi=300)
    plt.close(fig)

    # 6) karşılaştırma özeti: uyum ve κ (bootstrap GA)
    keys = ["yildiz_etiketi_vs_insan", "OOF_TFIDF_LR_vs_insan", "T02_vs_insan", "yildiz_etiketi_vs_insan_memnuniyet_sinifi"]
    lab = ["Yıldız etiketi\n↔ insan dilsel", "OOF TF-IDF+LR\n↔ insan dilsel", "T02 (örneklem-içi)\n↔ insan dilsel",
           "Yıldız etiketi\n↔ insan memnuniyet"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for off, met, ci, col, nm in ((-0.2, "uyum", "uyum_boot95", "#2370cd", "Uyum"),
                                  (0.2, "cohen_kappa", "cohen_kappa_boot95", "#0f8a5f", "Cohen κ")):
        v = [R["karşılaştırmalar"][k][met] for k in keys]
        c = np.array([R["karşılaştırmalar"][k][ci] for k in keys])
        ax.bar(np.arange(4) + off, v, 0.4, color=col, label=nm, yerr=[np.array(v) - c[:, 0], c[:, 1] - np.array(v)],
               capsize=4, ecolor="#1f2328")
        for i, y in enumerate(v):
            ax.text(i + off, c[i, 1] + 0.02, tr(y), ha="center", fontsize=8)
    ax.set_xticks(range(4), lab, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(comma)
    ax.set_title("A60 örneklem-içi uyum (ham, doğal dağılıma ağırlıksız); hata çubuğu: yıldız-tabakalı bootstrap %95 GA",
                 fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "uyum_ve_kappa.png", dpi=300)
    plt.close(fig)


_MEASURE = re.compile(r"\b(boy|kilo|çeki|ceki)\s*\d+\s*(kg|cm)?|\b\d+\s*(kg|cm)\b", re.I)
_BRANDS = re.compile(r"\b(sleepy|kotex|ugg|sürat kargo|ptt)\b", re.I)
_HEALTH = re.compile(r"\b(hamile\w*|gebe\w*|emzir\w*)", re.I)  # özel nitelikli (sağlık) kişisel veri


def mask(text: str) -> str:
    from sentimenttr.transformer_integration import mask_mentions

    t = mask_mentions(str(text))
    t = re.sub(r"\S+@\S+", "[E-POSTA]", t)
    t = re.sub(r"(\+?\d[\d\s-]{8,}\d)", "[NUMARA]", t)
    t = _MEASURE.sub("[ÖLÇÜ]", t)
    t = _BRANDS.sub("[MARKA]", t)
    t = _HEALTH.sub("[SAĞLIK BİLGİSİ]", t)
    return t if len(t) <= 220 else t[:217].rstrip() + "…"


EXAMPLE_IDS = [  # sıra numaraları (A60 içinde); seçim: her uyuşmazlık türü + model hatası + tutarlılık örneği
    (1, "3★ ama metin açıkça olumsuz"), (42, "3★ ama metin açıkça olumsuz (uzun şikâyet)"),
    (45, "3★ ama kısa ve olumsuz"), (43, "3★ ama metin olumlu"), (33, "3★, karışık süreç ama sonuç olumlu"),
    (5, "3★ ve gerçek Nötr (ılımlı değerlendirme)"), (48, "3★ ve gerçek Nötr (karışık)"),
    (51, "4★ ama çekinceli: dilsel Nötr"), (57, "4★ ama çekinceli: dilsel Nötr; T02 Olumsuz"),
    (60, "4★ ama dilsel olumsuz (belirsiz işaretli)"), (11, "4★ ama karışık, memnuniyet düşük"),
    (37, "2★ ama karışık: dilsel Nötr"), (30, "2★, bilgi veren çok kısa metin"), (21, "1★ ama karışık"),
    (53, "İroni: 'güya'"), (19, "T02 hatası: kısa olumsuz beden şikâyeti Nötr tahmin edildi"),
    (13, "İç tutarlılık uyarısı: Olumsuz etiket, olumlu gerekçe"),
]


def write_examples(m: pd.DataFrame) -> None:
    EXAMPLES.parent.mkdir(parents=True, exist_ok=True)
    by = m.set_index("sira")
    lines = ["# G81 — Açıklayıcı örnekler (A60, maskelenmiş)", "",
             "> Git dışı (gerçek yorum metni). Ürün adı yazılmaz; @kullanıcı, URL, e-posta, telefon, beden ölçüsü ve marka",
             "> adları maskelenir. Etiketler değerlendiricinindir (tek değerlendirici, YZ danışmanlı); 'insan' etiketi kesin",
             "> doğru kabul edilmez. T02 bu kayıtlarla eğitildi (örneklem-içi).", "",
             "| # | Tür | Metin (maskeli) | Yıldız | Yıldız etiketi | İnsan dilsel | İnsan memnuniyet | İşaret | Güven | T02 | OOF LR |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sira, kind in EXAMPLE_IDS:
        r = by.loc[sira]
        fl = ", ".join(n for c, n in (("karisik_duygu", "karışık"), ("belirsiz", "belirsiz"),
                                       ("yetersiz_bilgi", "yetersiz"), ("ironi", "ironi")) if int(r[c])) or "—"
        sat = "Karar verilemiyor" if np.isnan(r["sat"]) else str(int(r["sat"]))
        lines.append(f"| {sira} | {kind} | {mask(r['yorum_metni']).replace('|', '/')} | {int(r['_gizli_ozgun_yildiz'])} | "
                     f"{r['_gizli_ozgun_etiket']} | {r['dilsel_duygu']} | {sat} | {fl} | {int(r['guven'])} | {r['t02']} | "
                     f"{r['_gizli_model_tahmini']} |")
    EXAMPLES.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    from sentimenttr.datacentric.veri import load_research_frames

    sys.stdout.reconfigure(encoding="utf-8")
    m = load(argv[0] if argv else None)
    v = validate(m, m.attrs["dosya"])
    if v["eksik"] or v["tekrarlı_review_id"] or v["kuyruk_dışı_review_id"]:
        print(json.dumps(v, ensure_ascii=False, indent=1))
        raise SystemExit("Etiketler eksik/tekrarlı; analiz yapılmadı.")
    fr = load_research_frames()
    share = {int(k): float(x) for k, x in fr["fit"]["rating"].value_counts(normalize=True).items()}
    provenance = {"A60_fit_içinde": int(m["review_id"].isin(fr["fit"]["review_id"]).sum()),
                  "A60_dev_içinde": int(m["review_id"].isin(fr["dev"]["review_id"]).sum()),
                  "A60_val_içinde": int(m["review_id"].isin(fr["val"]["review_id"]).sum()),
                  "A60_A_temsili_alt_kümesi": bool(set(m["review_id"]) <= set(H.load_queue("A_temsili")["review_id"])),
                  "yıldız_başına_kayıt": {f"{int(k)}★": int(c) for k, c in m["_gizli_ozgun_yildiz"].value_counts().sort_index().items()},
                  "fit_doğal_yıldız_payı": {f"{k}★": round(share[k], 4) for k in sorted(share)}}
    m["t02"], t02_info = t02_predict(m["yorum_metni"].tolist())
    R = analyse(m, share)
    out = {
        "aşama": "G81", "durum": "tamamlandı",
        "tasarım": {"kuyruk": QUEUE, "bölüm": "fit (yalnız)", "seçim": "A_temsili (fit'ten yıldız-tabakalı rastgele 5×30, "
                    "tohum 42, karıştırılmış) içinden her yıldızdan kuyruk sırasındaki ilk 12 kayıt",
                    "değerlendirici_sayısı": 1,
                    "yapay_zekâ_danışmanlığı": "Değerlendirici bazı kayıtlarda ChatGPT'ye danıştığını beyan etti; nihai "
                    "kararları kendisi verdi. Hangi kayıtlarda danışıldığı kayıtlı değildir. Bu nedenle çalışma tamamen "
                    "bağımsız ya da kör insan etiketlemesi DEĞİLDİR: 'yapay zekâ danışmanlı tek değerlendiricili doğrulama'.",
                    "arayüz_gizlemesi": "Etiketleme arayüzü yıldızı, özgün etiketi, model tahminini ve güveni kuyruk "
                    "bitene kadar göstermedi (G81 öncesi doğrulandı). Dış danışmanlığa ne iletildiği bilinmiyor.",
                    "referans": "değerlendiricinin dilsel duygu etiketi (altın etiket değildir)",
                    "T02_notu": "A60 kayıtları T02'nin eğitim bölümündedir (fit) → T02 karşılaştırması örneklem-içi, iyimser.",
                    "OOF_LR_notu": "G63 fold dışı TF-IDF+LR (P2, C=0,25): kayıt, tahmin eden modelin eğitiminde yoktu.",
                    "ağırlıklandırma": "ağırlıklı değerler fit'in doğal yıldız payına göre; 5★ kayıt ağırlığı ≈3,9, "
                                      "yüksek varyanslı ve yaklaşık"},
        "köken": provenance, "doğrulama": v, "T02": t02_info, **R,
    }
    FE.mkdir(parents=True, exist_ok=True)
    (FE / "g81_insan_dogrulamasi.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_tables(R)
    figures(m, R, share)
    write_examples(m)
    cols = ["sira", "review_id", "_gizli_ozgun_yildiz", "_gizli_ozgun_etiket", "dilsel_duygu", "algilanan_memnuniyet",
            "sat", "karisik_duygu", "belirsiz", "yetersiz_bilgi", "ironi", "guven", "t02", "_gizli_model_tahmini",
            "uyusmazlik_nedeni", "gerekce"]
    m[cols].to_csv(PRIVATE, index=False, encoding="utf-8-sig")
    c = R["karşılaştırmalar"]
    print(json.dumps({k: {x: c[k][x] for x in ("n", "uyum", "cohen_kappa", "macro_f1", "uyum_ağırlıklı")} for k in c},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
