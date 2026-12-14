"""G63/G64 — eğitim verisi (yalnız fit) etiket kalitesi, insan inceleme kuyrukları ve gürültü-farkında ağırlık deneyi.

1. fit üzerinde 5 katlı grup-ayrık OOF (TF-IDF + LR; dev/val/test hiç görülmez)
2. Confident Learning (prune_by_noise_rate), sınıf/yıldız kırılımı, G19 ile örtüşme
3. Yıldız–metin tutarsızlığı (çok olumlu metin + 1–2★, çok olumsuz metin + 4–5★) — yalnız analiz
4. Normalleştirilmiş metin gruplarında çoğunluk-oyu tavanı (varsayımları raporda)
5. Kuyruk A (temsilî, yıldız-tabakalı 150) ve kuyruk B (hedefli 300) → reports/manual_review/ (git'e girmez)
6. Gürültü-farkında ağırlık deneyi (bayraklı fit kayıtlarına düşük ağırlık) → dev'de karşılaştırma

Etiketler değiştirilmez, kayıt silinmez.
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.datacentric import deney as X
from sentimenttr.datacentric import etiket as L
from sentimenttr.datacentric import onisleme as O
from sentimenttr.datacentric.veri import fingerprint, internal_folds, load_research_frames
from sentimenttr.transfer.data import dev_folds

PRED = config.PROJECT_ROOT / "artifacts" / "evaluation" / "datacentric"
QUEUE_DIR = config.PROJECT_ROOT / "reports" / "manual_review"
OUT = X.OUT / "g63_etiket_kalitesi.json"
POS = ("güzel", "harika", "mükemmel", "süper", "beğendim", "memnun", "tavsiye", "kaliteli", "teşekkür", "bayıldım")
NEG = ("kötü", "berbat", "rezalet", "iade", "beğenmedim", "kırık", "bozuk", "sahte", "pişman", "değmez", "yırtık")


def norm_key(s: str) -> str:
    t = O._rep(O.p2(s)).replace("<UZAT>", "")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main(C: float = 0.25, view: str = "P2") -> None:
    t0 = time.time()
    PRED.mkdir(parents=True, exist_ok=True)
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    F = load_research_frames()
    fit, dev = F["fit"], F["dev"]
    y = fit["label_id"].to_numpy()
    txt = O.make_view(fit["cased_masked"], view)
    folds = internal_folds(fit, k=5, by="group", seed=42)
    oof_path = PRED / f"oof_fit_{view}_C{C}.npy"
    if oof_path.exists():
        oof = np.load(oof_path)
    else:
        oof = np.zeros((len(fit), 3))
        for k in range(5):
            tr, te = folds != k, folds == k
            oof[te] = X.tfidf_lr(txt[tr], y[tr], {"te": txt[te]}, C=C)["te"]
            print(f"OOF kat {k} bitti ({time.time() - t0:.0f}s)", flush=True)
        np.save(oof_path, oof.astype(np.float32))
    oof_f1 = X.E.short(X.E.report(y, X.logp(oof), partition="fit-oof"))
    flags, cl = L.find_issues(oof, y)
    sc, ent = L.self_confidence(oof, y), L.entropy(oof)
    star = fit["rating"].to_numpy()  # yalnız analiz
    words = fit["cased_masked"].str.split().str.len().to_numpy()
    low = fit["cased_masked"].map(O.tr_lower)
    grp_labels = fit.groupby("group")["label_id"].nunique()
    gconf = fit["group"].map(grp_labels).to_numpy() > 1
    by_class = {}
    for i, c in enumerate(L.CLASSES):
        m = y == i
        by_class[c] = {"kayıt": int(m.sum()), "bayraklı": int(flags[m].sum()), "pay": round(float(flags[m].mean()), 4),
                       "ort_öz_güven": round(float(sc[m].mean()), 4)}
    by_star = {f"{s}★": {"kayıt": int((star == s).sum()), "bayrak_payı": round(float(flags[star == s].mean()), 4)}
               for s in range(1, 6)}
    # G19 ile örtüşme
    g19 = pd.read_parquet(config.ARTIFACTS_DIR / "evaluation" / "g19" / "oof_etiket_bayraklari.parquet")
    flag_col = next((c for c in g19.columns if "flag" in c.lower() or "bayrak" in c.lower() or "issue" in c.lower()), None)
    overlap = None
    if flag_col is not None:
        g = g19.set_index("review_id")[flag_col].reindex(fit["review_id"]).fillna(False).astype(bool).to_numpy()
        overlap = {"g19_sütunu": flag_col, "g19_bayraklı_fit": int(g.sum()), "g58_bayraklı": int(flags.sum()),
                   "ortak": int((g & flags).sum()), "jaccard": round(float((g & flags).sum() / max(1, (g | flags).sum())), 4)}
    # yıldız–metin tutarsızlığı
    inconsist = {
        "çok_olumlu_metin_1-2★": int(((oof[:, 2] > 0.95) & (star <= 2)).sum()),
        "çok_olumsuz_metin_4-5★": int(((oof[:, 0] > 0.90) & (star >= 4)).sum()),
        "çok_olumlu_metin_3★": int(((oof[:, 2] > 0.95) & (star == 3)).sum()),
        "3★_kayıt": int((star == 3).sum()),
        "not": "OOF olasılıkları TF-IDF modelinden; 'çok olumlu metin' model yargısıdır, insan yargısı değildir.",
    }
    # normalleştirilmiş metin gruplarında çoğunluk-oyu tavanı (yalnız fit içi)
    keys = fit["cased_masked"].map(norm_key)
    kdf = pd.DataFrame({"k": keys, "y": y})
    sizes = kdf.groupby("k")["y"].transform("size")
    multi = kdf[sizes >= 2]
    maj = multi.groupby("k")["y"].agg(lambda s: s.value_counts().idxmax())
    pred_maj = multi["k"].map(maj).to_numpy()
    ceiling = {"tekrarlı_anahtar_kayıt": int(len(multi)), "fit_payı": round(len(multi) / len(fit), 4),
               "sınıf_payı_tekrarlı": {c: round(float((multi["y"] == i).sum() / max(1, (y == i).sum())), 4)
                                        for i, c in enumerate(L.CLASSES)},
               "çoğunluk_oyu_duyarlılık": {c: round(float((pred_maj[multi["y"].to_numpy() == i] == i).mean()), 4)
                                            for i, c in enumerate(L.CLASSES)},
               "varsayım": "Normalleştirilmiş (küçük harf, harf tekrarı, noktalama) metni aynı olan kayıtlar için metin-yalnız "
                           "en iyi karar çoğunluk etiketidir. Yalnız tekrar eden kısa metinleri kapsar; genel üst sınır DEĞİLDİR."}
    # kuyruklar
    tr_low = low.to_numpy()
    pos_cue = np.array([any(w in s for w in POS) for s in tr_low])
    neg_cue = np.array([any(w in s for w in NEG) for s in tr_low])
    contrast = np.array([any(f" {c} " in f" {s} " for c in O.CONTRAST) for s in tr_low])
    preproc = fit["cased_masked"].str.contains(O._EMOJI_RE.pattern, regex=True).to_numpy() & (words <= 2)
    sig = pd.DataFrame({"review_id": fit["review_id"], "group_conflict": gconf, "self_conf": sc, "entropy": ent,
                        "flag": flags, "n_words": words, "contrast": contrast, "pos_cue": pos_cue, "neg_cue": neg_cue,
                        "preproc_risk": preproc, "label_id": y, "star": star,
                        "pred": oof.argmax(1), "margin": oof.max(1) - sc})
    sig["öneri_kategori"] = L.categorize(sig)
    cat_counts = sig[sig["flag"]].groupby(["öneri_kategori", "label_id"]).size().unstack(fill_value=0)
    cat_counts.columns = [L.CLASSES[c] for c in cat_counts.columns]
    rng = np.random.default_rng(42)
    qa = pd.concat([sig[sig["star"] == s].sample(n=30, random_state=int(rng.integers(1e9))) for s in range(1, 6)])
    qa = qa.sample(frac=1, random_state=42)
    cand = sig[sig["flag"] & ~sig["review_id"].isin(qa["review_id"])]
    qb = pd.concat([cand[cand["label_id"] == i].sort_values("margin", ascending=False).head(100) for i in range(3)])
    qb = qb.sample(frac=1, random_state=7)
    base = fit.set_index("review_id")
    for name, q in (("A_temsili", qa), ("B_hedefli", qb)):
        out = pd.DataFrame({
            "kuyruk": name, "sira": np.arange(1, len(q) + 1), "review_id": q["review_id"].to_numpy(),
            "urun_adi": base.loc[q["review_id"], "product_name"].to_numpy(),
            "yorum_metni": base.loc[q["review_id"], "raw_text"].to_numpy(),
            "_gizli_ozgun_yildiz": q["star"].to_numpy(), "_gizli_ozgun_etiket": [L.CLASSES[i] for i in q["label_id"]],
            "_gizli_model_tahmini": [L.CLASSES[i] for i in q["pred"]],
            "_gizli_model_oz_guven": q["self_conf"].round(3).to_numpy(),
            "_gizli_oneri_kategori": q["öneri_kategori"].to_numpy(),
        })
        out.to_csv(QUEUE_DIR / f"g64_kuyruk_{name}.csv", index=False, encoding="utf-8-sig")
    # gürültü-farkında ağırlık deneyi (fit'te eğit, dev'de ölç)
    dfold = dev_folds(dev["group"].to_numpy())
    y_dev = dev["label_id"].to_numpy()
    dv = O.make_view(dev["cased_masked"], view)
    weighting = {}
    for name, w in (("taban", np.ones(len(y))), ("bayrak_0.5", np.where(flags, 0.5, 1.0)),
                    ("bayrak_0.2", np.where(flags, 0.2, 1.0)),
                    ("öz_güven_yumuşak", np.clip(0.3 + 0.7 * sc / np.array(cl["thresholds"])[y], 0.3, 1.0))):
        t = time.time()
        r = X.tfidf_lr(txt, y, {"dev": dv}, C=C, sample_weight=w)
        ev = X.dev_eval(r["dev"], y_dev, dfold)
        weighting[name] = {"dev_cf": ev["dev_cf"], "sn": round(time.time() - t, 1)}
        X.Deney(f"G63_agirlik_{name}", "Olası etiket gürültüsünü düşük ağırlıklandırmak dev Macro-F1/Nötr F1'i artırır",
                {"view": view, "C": C, "weight": name}, fingerprint(fit), sure_sn=weighting[name]["sn"],
                metrikler={"dev_cf": ev["dev_cf"]}).kaydet()
        print(f"ağırlık {name:18s} dev_cf {ev['dev_cf']['macro_f1']:.4f} Nötr {ev['dev_cf']['f1_Nötr']:.4f}", flush=True)
    res = {"oof": {"model": f"TF-IDF(sözcük 1–2 + karakter 2–5) + LR C={C}, görünüm {view}", "folds": "5, StratifiedGroupKFold(metin grubu)",
                   "metrics": oof_f1},
           "confident_learning": {**cl, "bayraklı_toplam": int(flags.sum()), "sınıf": by_class, "yıldız": by_star},
           "g19_örtüşme": overlap, "yıldız_metin_tutarsızlığı": inconsist, "tekrarlı_metin_tavanı": ceiling,
           "önerilen_kategori_dağılımı_bayraklı": cat_counts.to_dict(),
           "kuyruklar": {"A_temsili": {"n": len(qa), "tasarım": "yıldız-tabakalı rastgele 5×30, fit"},
                         "B_hedefli": {"n": len(qb), "tasarım": "CL bayraklı, sınıf başına 100, marj sıralı"},
                         "konum": "reports/manual_review/ (yorum metni içerir; git'e girmez)"},
           "ağırlık_deneyi_dev": weighting, "sure_sn": round(time.time() - t0, 1),
           "politika": "Etiket değiştirilmedi, kayıt silinmedi; bayrak hüküm değildir."}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("oof", "g19_örtüşme", "yıldız_metin_tutarsızlığı", "tekrarlı_metin_tavanı")},
                     ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res["confident_learning"]["sınıf"], ensure_ascii=False))


if __name__ == "__main__":
    main()
