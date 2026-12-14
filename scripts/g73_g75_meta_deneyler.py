"""G73–G75 — G70 yığınından gerçekten farklı üst-düzey birleştiriciler, Nötr sınır uzmanları ve gürültü farkındalığı.

Protokol (G67 ile aynı, ``sentimenttr.datacentric.meta`` başlığına bakın):
- Üst-öğrenici dev'de grup-ayrık 5 katlı dış çapraz uydurmayla eğitilir/değerlendirilir; hiperparametre iç katlarda
  (farklı tuz) ofset-adil Macro-F1 ile seçilir; karar ofsetleri dev'de çapraz uydurulur.
- Aday sıralaması YALNIZ dev çapraz uydurma skoruyla yapılır. Validation her aday için bir kez ölçülür; T02'ye karşı
  eşleştirilmiş grup bootstrap (2000) + Holm. Test yüklenmez.

Çıktılar: ``reports/data_centric_research/g73_g75_meta.json`` (tam aile; alt küme koşusu ``g73_g75_meta_altkume.json``),
deney kaydı, ``artifacts/evaluation/datacentric/g73_*.npy``.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from sentimenttr import config
from sentimenttr.datacentric import birlestirme as B
from sentimenttr.datacentric import deney as X
from sentimenttr.datacentric import meta as MT
from sentimenttr.datacentric import onisleme as O
from sentimenttr.datacentric.veri import fingerprint, load_research_frames
from sentimenttr.lab import decision
from sentimenttr.transfer import evaluation as E
from sentimenttr.transfer.data import dev_folds

PRED = config.PROJECT_ROOT / "artifacts" / "evaluation" / "datacentric"
OUT = X.OUT / "g73_g75_meta.json"
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def load_inputs():
    F = load_research_frames()
    dev, val = F["dev"], F["val"]
    M = B.load_members()
    lex = {k: np.load(PRED / f"LEX_P4_C0.{k}.npy").astype(np.float64) for k in ("dev", "val")}
    M["LEX"] = (np.log(np.clip(lex["dev"], 1e-9, 1)), np.log(np.clip(lex["val"], 1e-9, 1)))
    M = {k: (B.lsm(a), B.lsm(b)) for k, (a, b) in M.items()}
    three = [k for k in M if M[k][0].shape[1] == 3]
    ling = {k: O.linguistic_features(F[k]["cased_masked"]) for k in ("dev", "val")}
    return F, dev, val, M, three, ling


def build_sets(M, three, ling):
    sets = {}
    for part, i in (("dev", 0), ("val", 1)):
        base = np.hstack([M[m][i] for m in three] + [M["MT5"][i]])
        mf, mnames = MT.meta_features([M[m][i] for m in three if m != "LEX"], M["MT5"][i])
        tf = MT.text_features(ling[part].to_numpy(float))
        sets.setdefault("BASE", {})[part] = base
        sets.setdefault("META", {})[part] = np.hstack([base, mf])
        sets.setdefault("FULL", {})[part] = np.hstack([base, mf, tf])
        sets.setdefault("LOGP3", {})[part] = np.hstack([M[m][i] for m in three])
    names = {"meta": mnames, "text": list(ling["dev"].columns)}
    return sets, names


def select(Xd, y, g, fits: dict, weight_fn=None, wrap=None):
    """İç katlarda (dış katlardan farklı tuz) ofset-adil Macro-F1 ile hiperparametre seçimi."""
    inner = B.group_folds(g, 5, "inner")
    off = B.group_folds(g, 2, "offset")
    sc = {}
    for lab, f in fits.items():
        fit, Xin = (f, Xd) if wrap is None else wrap(f, Xd)
        p = MT.crossfit(Xin, y, inner, fit, MT.proba_apply, weight_fn)
        sc[lab] = round(E.crossfit_offset_score(p, y, off, grid=decision.OFFSET_GRID), 4)
    return max(sc, key=sc.get), sc


def main(only: set[str] | None = None) -> dict:
    t0 = time.time()
    F, dev, val, M, three, ling = load_inputs()
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    g_dev, g_val = dev["group"].to_numpy(), val["group"].to_numpy()
    folds = dev_folds(g_dev)
    outer = B.group_folds(g_dev, 5, "outer")
    fp = fingerprint(dev) + "|" + fingerprint(val)
    S, names = build_sets(M, three, ling)
    print(f"üyeler {three}+MT5 · özellik: BASE {S['BASE']['dev'].shape[1]}, FULL {S['FULL']['dev'].shape[1]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    ref = X.val_eval(np.exp(M["T02"][0]), y_dev, folds, np.exp(M["T02"][1]), y_val)
    res: dict[str, dict] = {}
    probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def record(name, hyp, p_dev, p_val, cfg, yeni=True):
        ev = X.val_eval(p_dev, y_dev, folds, p_val, y_val)
        res[name] = {"hipotez": hyp, "yeni_mi": yeni, "cfg": cfg, **ev}
        probs[name] = (p_dev, p_val)
        d, v = ev["dev_cf"], ev["val_offset"]
        print(f"{name:34s} dev_cf {d['macro_f1']:.4f} (Nötr {d['f1_Nötr']:.3f}) | val {v['macro_f1']:.4f} "
              f"Nötr {v['f1_Nötr']:.3f} P {v['precision_Nötr']:.3f} R {v['recall_Nötr']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def run(name, hyp, feat, fits, weight_fn=None, wrap=None, cfg_extra=None):
        if only and name not in only:
            return
        ts = time.time()
        Xd, Xv = S[feat]["dev"], S[feat]["val"]
        lab, sc = select(Xd, y_dev, g_dev, fits, weight_fn, wrap)
        fit, Xd_in = (fits[lab], Xd) if wrap is None else wrap(fits[lab], Xd)
        _, Xv_in = (None, Xv) if wrap is None else wrap(fits[lab], Xv, apply_only=True)
        p_dev = MT.crossfit(Xd_in, y_dev, outer, fit, MT.proba_apply, weight_fn)
        w_all = weight_fn(Xd_in, y_dev, np.arange(len(y_dev))) if weight_fn else None
        model = fit(Xd_in, y_dev, w_all)
        p_val = model.predict_proba(Xv_in)
        record(name, hyp, p_dev, p_val, {"özellik": feat, "seçilen": lab, "iç_skorlar": sc,
                                         "sure_sn": round(time.time() - ts, 1), **(cfg_extra or {})})
        return model

    # ---- M0: G70 yığınının yeniden üretimi (referans; yeni değil)
    if not only or "M0_G70_yigin" in only:
        st = B.stack(S["BASE"]["dev"], y_dev, S["BASE"]["val"], g_dev)
        record("M0_G70_yigin", "G70 referansı: log-olasılıklar üzerinde çok terimli LR", st["p_dev"], st["p_val"],
               {"özellik": "BASE", "C": st["C"]}, yeni=False)

    # ---- M9: G74 ölçekleme ablasyonundan (yalnız dev) doğan izleme adayı — ölçeksiz LR + belirsizlik özellikleri
    if not only or "M9_olceksiz_yigin+belirsizlik" in only:
        ts = time.time()
        st = B.stack(S["META"]["dev"], y_dev, S["META"]["val"], g_dev, grid=C_GRID)
        record("M9_olceksiz_yigin+belirsizlik", "Belirsizlik/anlaşmazlık özetleri, G70 ile aynı ölçeksiz LR'ye "
               "eklenince bilgi katar (M1'deki düşüş standartlaştırmadan kaynaklanıyordu; G74 ablasyonu)",
               st["p_dev"], st["p_val"], {"özellik": "META", "seçilen": f"C={st['C']}",
                                          "iç_skorlar": {f"C={k}": round(v, 4) for k, v in st["C_scores"].items()},
                                          "sure_sn": round(time.time() - ts, 1), "kaynak": "G74 ablasyonu (dev)"})

    lrs = {f"C={c}": MT.lr_fit(c) for c in C_GRID}
    # ---- G73
    run("M1_yigin+belirsizlik", "Güven, marj ve modeller arası anlaşmazlık özetleri doğrusal yığına bilgi ekler",
        "META", lrs)
    run("M2_yigin+belirsizlik+metin", "Dilsel özellikler (uzunluk, olumsuzlama, karşıtlık, emoji, noktalama) hangi "
        "modele güvenileceğini belirlemeye yardım eder", "FULL", lrs)
    hgb = {f"d={d},it={it}": MT.hgb_fit(d, it) for d in (2, 3) for it in (150, 300)}
    run("M3_sig_gradyan_artirma", "Sığ, düzenlileştirilmiş gradyan artırma doğrusal olmayan etkileşimleri yakalar",
        "FULL", hgb)
    n3 = len(three)
    blends = {f"l2={l}": MT.blend_fit(n3, l) for l in (1e-4, 1e-3, 1e-2)}
    run("M4_sinifa_ozel_kisitli_fuzyon", "Sınıfa özel kısıtlı logit ağırlıkları küçük dev'de yığından daha az "
        "varyanslıdır", "LOGP3", blends)
    gcol = S["BASE"]["dev"].shape[1] + names["meta"].index("disagree")
    run("M5_anlasmazlik_kapili_uzmanlar", "Modellerin anlaştığı ve anlaşmadığı bölgeler farklı birleştirme kuralı "
        "gerektirir (sert kapılı uzmanlar karışımı)", "FULL", {f"C={c}": MT.gated_fit(gcol, c) for c in C_GRID},
        cfg_extra={"kapı": "disagree"})
    # ---- G74: Nötr sınır uzmanları
    run("M6_ikili_sinir_uzmanlari", "Olumsuz/Nötr ve Nötr/Olumlu sınırları ayrı uzmanlarla öğrenilir; çift "
        "birleştirme (Wu-Lin-Weng) olasılık tutarlılığını korur", "FULL",
        {f"C={c}": MT.pairwise_fit(c) for c in C_GRID})

    # ---- G75: gürültü farkındalığı (ağırlık/hedef yalnız eğitim parçasından)
    def rel_w(C):
        def fn(Xtr, ytr, idx):
            inner = B.group_folds(g_dev[idx], 5, "rel")
            p = MT.crossfit(Xtr, ytr, inner, MT.lr_fit(C), MT.proba_apply)
            return MT.reliability_weights(p, ytr)
        return fn

    best_c2 = res.get("M2_yigin+belirsizlik+metin", {}).get("cfg", {}).get("seçilen", "C=0.03")
    c2 = float(best_c2.split("=")[1])
    run("M7_guvenilirlik_agirlikli_meta", "Sınıf toplamını koruyan, eğitim-içi OOF güvenilirlik ağırlıkları "
        "olası gürültülü kayıtların meta-model üzerindeki etkisini azaltır", "FULL",
        {f"C={c2}": MT.lr_fit(c2)}, weight_fn=rel_w(c2), cfg_extra={"C_M2_den": c2, "floor": 0.3, "q": 0.2})

    def soft_wrap(f, Xm, apply_only=False):
        idx = np.arange(len(Xm), dtype=float)[:, None]
        Xa = np.hstack([Xm, idx])
        if apply_only:
            return None, Xa

        def fit(Xtr, ytr, w=None):
            ii = Xtr[:, -1].astype(int)
            Xs, ys, ws = MT.soft_target_rows(Xtr[:, :-1], ytr, g_dev[ii], w)
            return _Stripped(f(Xs, ys, ws))
        return fit, Xa

    run("M8_grup_yumusak_hedef_meta", "Aynı metin grubundaki çelişkili etiketlerin ampirik dağılımı meta-modelde "
        "yumuşak hedef olarak kullanılır (etiket değişmez)", "FULL", {f"C={c2}": MT.lr_fit(c2)}, wrap=soft_wrap,
        cfg_extra={"C_M2_den": c2})

    # ---- sıralama (yalnız dev) ve validation karşılaştırması
    new = {k: v for k, v in res.items()}
    order = sorted(new, key=lambda k: -new[k]["dev_cf"]["macro_f1"])
    preds = {k: res[k].pop("_pred") for k in res}
    boots = E.compare_to_reference(y_val, g_val, preds, ref["_pred"], reps=2000)
    for k, b in boots.items():
        res[k]["vs_T02"] = {"diff": round(b["diff"], 4), "ci95": [round(x, 4) for x in b["ci95"]],
                            "p_holm": round(b["p_holm"], 4)}
    for k in res:
        np.save(PRED / f"g73_{k.split('_')[0]}_dev.npy", probs[k][0].astype(np.float32))
        np.save(PRED / f"g73_{k.split('_')[0]}_val.npy", probs[k][1].astype(np.float32))
    out = {"protokol": "dev 5-kat grup-ayrık dış çapraz uydurma; iç katlarda hiperparametre; ofsetler dev'de; "
                       "val bir kez; test yok", "üyeler": three + ["MT5"], "özellik_adları": names,
           "referans_T02": {"dev_cf": ref["dev_cf"], "val_offset": ref["val_offset"]},
           "dev_sıralaması": order, "adaylar": res, "sure_sn": round(time.time() - t0, 1)}
    # alt küme koşusu (ör. yalnız M9'u yeniden üretmek) ana sonuç dosyasının üzerine YAZMAZ; Holm ailesi de farklıdır
    path = OUT if not only else OUT.with_name("g73_g75_meta_altkume.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k, v in res.items():
        X.Deney(f"G73_{k}", v["hipotez"], v["cfg"], fp, sure_sn=v["cfg"].get("sure_sn", 0),
                metrikler={"dev_cf": v["dev_cf"], "val_offset": v["val_offset"], "vs_T02": v["vs_T02"]}).kaydet()
    print("dev sıralaması:", order)
    for k in order:
        print(f"  {k:34s} dev {res[k]['dev_cf']['macro_f1']:.4f}  val {res[k]['val_offset']['macro_f1']:.4f}  "
              f"Δ {res[k]['vs_T02']['diff']:+.4f} CI {res[k]['vs_T02']['ci95']} p_holm {res[k]['vs_T02']['p_holm']}")
    return out


class _Stripped:
    def __init__(self, m):
        self.m = m

    def predict_proba(self, X):
        return self.m.predict_proba(X[:, :-1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(set(sys.argv[1:]) or None)
