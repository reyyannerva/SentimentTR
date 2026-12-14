"""G67 — kayıtlı transformer çıktılarıyla birleştirme deneyleri (eğitim yok, CPU, saniyeler).

Karar kuralı ve birleştirici yalnız dev'de uydurulur; validation bir kez ölçülür; test kullanılmaz.
Çıktı: ``reports/data_centric_research/g67_birlestirme.json`` + deney kaydı.
"""

from __future__ import annotations

import json
import time

import numpy as np

from sentimenttr.datacentric import birlestirme as B
from sentimenttr.datacentric import deney as X
from sentimenttr.datacentric.veri import fingerprint, load_research_frames
from sentimenttr.lab import decision
from sentimenttr.transfer import evaluation as E
from sentimenttr.transfer.data import dev_folds

OUT = X.OUT / "g67_birlestirme.json"


def main(extra: dict[str, tuple[np.ndarray, np.ndarray]] | None = None, tag: str = "") -> dict:
    t0 = time.time()
    F = load_research_frames()
    dev, val = F["dev"], F["val"]
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    g_dev, g_val = dev["group"].to_numpy(), val["group"].to_numpy()
    folds = dev_folds(g_dev)
    fp = fingerprint(dev) + "|" + fingerprint(val)
    M = B.load_members()
    if extra:
        M.update(extra)
    three = [k for k in M if M[k][0].shape[1] == 3]
    ref = X.val_eval(np.exp(M["T02"][0]), y_dev, folds, np.exp(M["T02"][1]), y_val)
    variants: dict[str, dict] = {}

    def add(name, hyp, p_dev, p_val, cfg):
        ev = X.val_eval(p_dev, y_dev, folds, p_val, y_val)
        variants[name] = {"hipotez": hyp, "cfg": cfg, **{k: v for k, v in ev.items() if k != "_pred"}, "_pred": ev["_pred"]}

    for m in three:
        add(f"tek:{m}", "tek model (referans)", np.exp(M[m][0]), np.exp(M[m][1]), {"members": [m]})
    no_qwen = [m for m in three if m != "K1b"]
    for name, mem in (("ortalama:tümü", three), ("ortalama:K1b_hariç", no_qwen),
                      ("ortalama:çeşitli(T02,K2,K3,K1b)", ["T02", "K2", "K3", "K1b"])):
        mem = [m for m in mem if m in M]
        add(name, "farklı temsillerin olasılık ortalaması hataları azaltır",
            np.mean([np.exp(M[m][0]) for m in mem], 0), np.mean([np.exp(M[m][1]) for m in mem], 0), {"members": mem})
    sets = {"yığın:3sınıf": three, "yığın:3sınıf+MT5": three + ["MT5"]}
    if extra:
        sets[f"yığın:3sınıf+MT5+{'+'.join(extra)}"] = three + ["MT5"] + [k for k in extra if k not in three]
        sets = {k: v for k, v in sets.items()}
    for name, mem in sets.items():
        mem = list(dict.fromkeys(m for m in mem if m in M))
        Xd = np.hstack([M[m][0] for m in mem])
        Xv = np.hstack([M[m][1] for m in mem])
        st = B.stack(Xd, y_dev, Xv, g_dev)
        add(name, "dev'de öğrenilen doğrusal birleştirici modellerin tamamlayıcı bilgisini kullanır",
            st["p_dev"], st["p_val"], {"members": mem, "C": st["C"], "C_scores": st["C_scores"]})
    # sıralı (ordinal) çözümleme — MT 5 yıldız başlığı
    es_dev, es_val = B.expected_star(M["MT5"][0]), B.expected_star(M["MT5"][1])
    t = B.fit_ordinal(es_dev, y_dev)
    pv = B.ordinal_pred(es_val, t)
    cf = np.empty(len(y_dev), int)
    for k in np.unique(folds):
        cf[folds == k] = B.ordinal_pred(es_dev[folds == k], B.fit_ordinal(es_dev[folds != k], y_dev[folds != k]))
    from sentimenttr.lab import metrics as LM

    variants["sıralı:MT5_beklenen_yıldız"] = {
        "hipotez": "yıldız sırasını koruyan karar (E[★] eşikleri) Nötr sınırını daha iyi yerleştirir", "cfg": {"thresholds": t},
        "dev_cf": E.short(LM.classification_report(y_dev, np.full((len(y_dev), 3), 1 / 3), pred=cf, partition="dev")),
        "val_offset": E.short(LM.classification_report(y_val, np.full((len(y_val), 3), 1 / 3), pred=pv, partition="val")),
        "_pred": pv}
    cands = {k: v["_pred"] for k, v in variants.items() if k != "tek:T02"}
    boots = E.compare_to_reference(y_val, g_val, cands, ref["_pred"], reps=2000)
    preds = {k: v.pop("_pred") for k, v in variants.items()}
    for k, b in boots.items():
        variants[k]["vs_T02"] = {"diff": round(b["diff"], 4), "ci95": [round(x, 4) for x in b["ci95"]],
                                 "p_holm": round(b["p_holm"], 4)}
    # tamamlayıcılık: ortak hata ve "herhangi biri doğru" tavanı
    div = {}
    for m in three:
        if m == "T02":
            continue
        d = E.diversity(preds[f"tek:{m}"], preds["tek:T02"], y_val)
        div[m] = {k: round(float(v), 4) for k, v in d.items()}
    any_ok = np.zeros(len(y_val), bool)
    for m in three:
        any_ok |= preds[f"tek:{m}"] == y_val
    oracle = {c: round(float(any_ok[y_val == i].mean()), 4) for i, c in enumerate(("Olumsuz", "Nötr", "Olumlu"))}
    out = {"referans_T02_val_offset": ref["val_offset"], "varyantlar": variants, "çeşitlilik_vs_T02": div,
           "herhangi_biri_doğru_duyarlılık": oracle, "not": "dev çapraz uydurma; val bir kez; test kullanılmadı",
           "sure_sn": round(time.time() - t0, 1)}
    path = OUT if not tag else OUT.with_name(f"g67_birlestirme_{tag}.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k, v in variants.items():
        vo = v["val_offset"]
        X.Deney(f"F_{tag}{k}", v["hipotez"], v["cfg"], fp, sure_sn=out["sure_sn"],
                metrikler={"dev_cf": v["dev_cf"], "val_offset": vo, "vs_T02": v.get("vs_T02")}).kaydet()
        print(f"{k:45s} dev_cf {v['dev_cf']['macro_f1']:.4f} | val {vo['macro_f1']:.4f} Nötr {vo['f1_Nötr']:.4f} "
              f"Olumsuz {vo['f1_Olumsuz']:.4f} | Δ {v.get('vs_T02', {}).get('diff', 0):+.4f} "
              f"p_holm {v.get('vs_T02', {}).get('p_holm', '-')}")
    print("herhangi biri doğru:", oracle)
    return out


if __name__ == "__main__":
    main()
