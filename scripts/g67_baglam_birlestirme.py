"""G65/G67 — sözcüksel ve ürün-bağlamlı modellerin transformer birleştiricisine katkısı + seçici tahmin analizi.

1. Yalnız fit'te üç TF-IDF modeli eğitilir; dev ve val olasılıkları üretilir:
   ``LEX``  yorum metni (taramada en iyi görünüm)
   ``URUN`` yalnız ürün adı (tanı tabanı — ürün kalitesi ezberini ölçer)
   ``LEXU`` yorum + ürün adı (bağlam-farkında; AYRI görev tanımı)
2. ``g67_birlestirme.main`` ile metin-yalnız (T02…K3 + LEX) ve bağlam-farkında (+URUN/LEXU) yığınlar dev'de
   çapraz uydurulur, validation'da bir kez ölçülür.
3. Seçici tahmin (risk–kapsama): en iyi metin-yalnız yığının güvenine göre kapsama–Macro-F1 eğrisi. Bu, tam veri
   Macro-F1'inin YERİNE GEÇMEZ; uygulamadaki "düşük güven" uyarısının değerini gösterir. Güven eşiği dev'de seçilir.

Yıldız / yıldızdan türetilmiş ürün istatistiği hiçbir modelde girdi DEĞİLDİR (ürün adı yalnız metindir).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from sentimenttr import config
from sentimenttr.datacentric import birlestirme as B
from sentimenttr.datacentric import deney as X
from sentimenttr.datacentric import onisleme as O
from sentimenttr.datacentric.veri import fingerprint, load_research_frames
from sentimenttr.lab import decision
from sentimenttr.transfer import evaluation as E
from sentimenttr.transfer.data import dev_folds

PRED = config.PROJECT_ROOT / "artifacts" / "evaluation" / "datacentric"
OUT = X.OUT / "g67_baglam_secici.json"


def _load_fusion():
    spec = importlib.util.spec_from_file_location("g67_birlestirme", config.PROJECT_ROOT / "scripts" / "g67_birlestirme.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g67_birlestirme"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    t0 = time.time()
    summ = json.loads((X.OUT / "g67_tarama_ozeti.json").read_text(encoding="utf-8"))
    C = summ.get("_best_C", 0.25)
    views = {k[2:]: v["dev_cf_macro_f1"] for k, v in summ.items() if k.startswith("B_")}
    view = max(views, key=views.get)
    print(f"seçilen görünüm {view} (dev {views[view]}), C={C}", flush=True)
    F = load_research_frames()
    fit, dev, val = F["fit"], F["dev"], F["val"]
    y = fit["label_id"].to_numpy()
    tv = {k: O.make_view(F[k]["cased_masked"], view) for k in ("fit", "dev", "val")}
    prod = {k: F[k]["product_name"].map(O.tr_lower) for k in ("fit", "dev", "val")}
    pv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    P = {"fit": pv.fit_transform(prod["fit"])}
    P.update({k: pv.transform(prod[k]) for k in ("dev", "val")})
    models = {}
    for name, kw, text in (
            ("LEX", {}, tv),
            ("URUN", {"char": None}, prod),
            ("LEXU", {"extra_train": P["fit"], "extra_apply": {"dev": P["dev"], "val": P["val"]}}, tv)):
        path = PRED / f"{name}_{view}_C{C}"
        if (path.with_suffix(".dev.npy")).exists():
            r = {"dev": np.load(path.with_suffix(".dev.npy")), "val": np.load(path.with_suffix(".val.npy"))}
        else:
            r = X.tfidf_lr(text["fit"], y, {"dev": text["dev"], "val": text["val"]}, C=C, **kw)
            np.save(path.with_suffix(".dev.npy"), r["dev"].astype(np.float32))
            np.save(path.with_suffix(".val.npy"), r["val"].astype(np.float32))
        models[name] = (X.logp(r["dev"]).astype(np.float64), X.logp(r["val"]).astype(np.float64))
        print(f"{name} hazır ({time.time() - t0:.0f}s)", flush=True)
    fus = _load_fusion()
    text_only = fus.main(extra={"LEX": models["LEX"]}, tag="metin")
    context = fus.main(extra=models, tag="baglam")
    # seçici tahmin: metin-yalnız en iyi yığın
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    M = B.load_members()
    M["LEX"] = models["LEX"]
    mem = [k for k in M if M[k][0].shape[1] == 3] + ["MT5"]
    mem = list(dict.fromkeys(mem))
    st = B.stack(np.hstack([M[m][0] for m in mem]), y_dev, np.hstack([M[m][1] for m in mem]), dev["group"].to_numpy())
    folds = dev_folds(dev["group"].to_numpy())
    ev = E.evaluate_model(X.logp(st["p_dev"]), y_dev, folds, X.logp(st["p_val"]), y_val)
    b = np.array(ev["offsets"])
    pred_dev = decision.apply_offsets(st["p_dev"], b)
    pred_val = decision.apply_offsets(st["p_val"], b)
    conf_dev, conf_val = st["p_dev"].max(1), st["p_val"].max(1)
    curve = []
    for cov in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5):
        thr = float(np.quantile(conf_dev, 1 - cov)) if cov < 1 else 0.0  # eşik DEV'de seçilir
        kv = conf_val >= thr
        rep = E.short(E.report(y_val[kv], X.logp(st["p_val"][kv]), pred=pred_val[kv], partition="val"))
        curve.append({"hedef_kapsama_dev": cov, "güven_eşiği": round(thr, 4), "val_kapsama": round(float(kv.mean()), 4),
                      "val_macro_f1": rep["macro_f1"], "val_f1_Nötr": rep["f1_Nötr"], "val_f1_Olumsuz": rep["f1_Olumsuz"],
                      "val_accuracy": rep["accuracy"],
                      "reddedilen_Nötr_payı": round(float((~kv & (y_val == 1)).sum() / (y_val == 1).sum()), 4)})
        print(curve[-1], flush=True)
    out = {"görünüm": view, "C": C, "seçici_tahmin": {"üyeler": mem, "C_stack": st["C"], "eğri": curve,
                                                       "uyarı": "Kapsama < 1 olduğunda metrik yalnız kabul edilen "
                                                                "kayıtlarda hesaplanır; tam veri Macro-F1'i değildir."},
           "metin_yalnız_dosya": "g67_birlestirme_metin.json", "bağlam_dosya": "g67_birlestirme_baglam.json",
           "sure_sn": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    X.Deney("S_secici_tahmin", "Düşük güvenli kayıtları insana yönlendirmek kabul edilen kayıtlarda Macro-F1'i artırır",
            {"members": mem, "view": view}, fingerprint(dev) + "|" + fingerprint(val), sure_sn=out["sure_sn"],
            metrikler={"eğri": curve}).kaydet()


if __name__ == "__main__":
    main()
