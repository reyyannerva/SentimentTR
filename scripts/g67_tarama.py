"""G62/G65/G67 — düşük maliyetli tarama (CPU, yalnız fit'te eğitim, dev'de karar; validation/test kullanılmaz).

Aşamalar:
  A  düzenlileştirme (C) — P2 görünümünde
  B  ön işleme görünümleri P0–P11
  C  ürün bağlamı: yalnız yorum / yalnız ürün adı (tanı tabanı) / yorum + ürün adı;
     ürün-ayrık iç bölümde (fit içinde, ürün grupları ayrık) genelleme denetimi
  D  dilsel özellikler (olumsuzlama, karşıtlık, emoji, noktalama, uzunluk) eklenmesi

Çıktılar: ``reports/data_centric_research/deney_kaydi.jsonl`` (+ ``g67_tarama_ozeti.json``),
dev/val olasılıkları ``artifacts/evaluation/datacentric/`` (satır düzeyi; git'e girmez).

Kullanım: ``python scripts/g67_tarama.py [--asama A,B,C,D]``
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse

from sentimenttr import config
from sentimenttr.datacentric import deney as X
from sentimenttr.datacentric import onisleme as O
from sentimenttr.datacentric.veri import fingerprint, internal_folds, load_research_frames
from sentimenttr.transfer.data import dev_folds

PRED = config.PROJECT_ROOT / "artifacts" / "evaluation" / "datacentric"
SUMMARY = X.OUT / "g67_tarama_ozeti.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", default="A,B,C,D")
    stages = set(ap.parse_args().asama.split(","))
    PRED.mkdir(parents=True, exist_ok=True)
    F = load_research_frames()
    fit, dev = F["fit"], F["dev"]
    y_fit, y_dev = fit["label_id"].to_numpy(), dev["label_id"].to_numpy()
    folds = dev_folds(dev["group"].to_numpy())
    fp = fingerprint(fit)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}

    def run(kid, hyp, cfg, tr_text, dv_text, save=False, **kw):
        t = time.time()
        r = X.tfidf_lr(tr_text, y_fit, {"dev": dv_text, "fit": tr_text}, **kw)
        ev = X.dev_eval(r["dev"], y_dev, folds, r["fit"], y_fit)
        d = X.Deney(kid, hyp, {**cfg, "n_features": int(r["_n_features"][0])}, fp, sure_sn=round(time.time() - t, 1),
                    metrikler=ev)
        d.kaydet()
        summary[kid] = {"dev_cf_macro_f1": ev["dev_cf"]["macro_f1"], "dev_cf_f1_Nötr": ev["dev_cf"]["f1_Nötr"],
                        "dev_cf_f1_Olumsuz": ev["dev_cf"]["f1_Olumsuz"], "dev_raw_macro_f1": ev["dev_raw"]["macro_f1"],
                        "gap": ev["gap_macro_f1"], "sn": d.sure_sn}
        SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{kid:28s} dev_cf {ev['dev_cf']['macro_f1']:.4f} | Nötr {ev['dev_cf']['f1_Nötr']:.4f} | "
              f"Olumsuz {ev['dev_cf']['f1_Olumsuz']:.4f} | açık {ev['gap_macro_f1']:.3f} | {d.sure_sn}s", flush=True)
        if save:
            np.save(PRED / f"{kid}_dev.npy", r["dev"].astype(np.float32))
        return ev

    cased_fit, cased_dev = fit["cased_masked"], dev["cased_masked"]
    best_c = summary.get("_best_C", 1.0)
    if "A" in stages:
        p2f, p2d = O.make_view(cased_fit, "P2"), O.make_view(cased_dev, "P2")
        res = {c: run(f"A_C{c}", "Düzenlileştirme fit–dev açığını azaltıp dev Macro-F1'i artırır", {"view": "P2", "C": c},
                      p2f, p2d, C=c)["dev_cf"]["macro_f1"] for c in (0.25, 0.5, 1.0, 2.0)}
        best_c = max(res, key=res.get)
        summary["_best_C"] = best_c
    if "B" in stages:
        for v in O.VIEWS:
            run(f"B_{v}", f"Ön işleme görünümü {v} duygu bilgisini korur/artırır (P2'ye göre)", {"view": v, "C": best_c},
                O.make_view(cased_fit, v), O.make_view(cased_dev, v), C=best_c)
    if "C" in stages:
        from sklearn.feature_extraction.text import TfidfVectorizer

        p2f, p2d = O.make_view(cased_fit, "P2"), O.make_view(cased_dev, "P2")
        pv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        prod_fit = pv.fit_transform(fit["product_name"].map(O.tr_lower))
        prod_dev = pv.transform(dev["product_name"].map(O.tr_lower))
        run("C_yalniz_urun", "Tanı tabanı: ürün adı tek başına ne kadar tahmin eder (ürün kalitesi ezberi)",
            {"input": "product_name", "C": best_c}, fit["product_name"].map(O.tr_lower), dev["product_name"].map(O.tr_lower),
            C=best_c, char=None)
        run("C_yorum_urun", "Ürün adı, kısa/belirsiz yorumları ayırt etmeye yardım eder (bağlam-farkında, ayrı görev)",
            {"input": "P2 + product_name tfidf", "C": best_c}, p2f, p2d, C=best_c,
            extra_train=prod_fit, extra_apply={"dev": prod_dev, "fit": prod_fit}, save=True)
        # ürün-ayrık iç bölüm: fit'in %20 ürünü dışarıda (fit içinde), model kalan ürünlerle eğitilir
        pf = internal_folds(fit, k=5, by="product_id", seed=42)
        tr, te = pf != 0, pf == 0
        for name, extra in (("yorum", None), ("yorum_urun", "p")):
            t = time.time()
            sub_fit, sub_te = fit[tr], fit[te]
            kw = {}
            if extra:
                pv2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                a = pv2.fit_transform(sub_fit["product_name"].map(O.tr_lower))
                b = pv2.transform(sub_te["product_name"].map(O.tr_lower))
                kw = {"extra_train": a, "extra_apply": {"te": b}}
            r = X.tfidf_lr(O.make_view(sub_fit["cased_masked"], "P2"), sub_fit["label_id"].to_numpy(),
                           {"te": O.make_view(sub_te["cased_masked"], "P2")}, C=best_c, **kw)
            yte = sub_te["label_id"].to_numpy()
            ev = X.E.evaluate_model(X.logp(r["te"]), yte, dev_folds(sub_te["group"].to_numpy()))
            kid = f"C_urun_ayrik_{name}"
            X.Deney(kid, "Ürün bağlamı görülmemiş ürünlere genelleşir mi (ürün-ayrık iç bölüm)",
                    {"input": name, "C": best_c, "held_out_products": int(sub_te["product_id"].nunique())}, fp,
                    sure_sn=round(time.time() - t, 1), metrikler={"heldout_cf": ev["dev_crossfit"]}).kaydet()
            summary[kid] = {"heldout_cf_macro_f1": ev["dev_crossfit"]["macro_f1"], "heldout_cf_f1_Nötr": ev["dev_crossfit"]["f1_Nötr"]}
            SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{kid:28s} ürün-ayrık cf {ev['dev_crossfit']['macro_f1']:.4f} | Nötr {ev['dev_crossfit']['f1_Nötr']:.4f}", flush=True)
    if "D" in stages:
        from sklearn.preprocessing import StandardScaler

        lf, ld = O.linguistic_features(cased_fit), O.linguistic_features(cased_dev)
        sc = StandardScaler().fit(np.log1p(lf.clip(lower=0)))
        a, b = sc.transform(np.log1p(lf.clip(lower=0))), sc.transform(np.log1p(ld.clip(lower=0)))
        run("D_P2_dilsel", "Açık dilsel özellikler (olumsuzlama, karşıtlık, emoji, noktalama) TF-IDF'e ek sinyal verir",
            {"view": "P2", "C": best_c, "features": list(lf.columns)}, O.make_view(cased_fit, "P2"),
            O.make_view(cased_dev, "P2"), C=best_c, extra_train=sparse.csr_matrix(a),
            extra_apply={"dev": sparse.csr_matrix(b), "fit": sparse.csr_matrix(a)})
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
