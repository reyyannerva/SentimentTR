"""G80 — uygulamanın Model Laboratuvarı ve README için G71–G80 özet JSON'u (yalnız mevcut sonuç dosyalarından).

Çıktı: ``reports/metrics/g71_g80_ozet.json``. Test değeri yalnız T02 için ve ayrı alanda tutulur.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from sentimenttr import config

ROOT = config.PROJECT_ROOT
DCR = ROOT / "reports" / "data_centric_research"
FE = ROOT / "reports" / "final_evidence"
OUT = ROOT / "reports" / "metrics" / "g71_g80_ozet.json"


def main() -> dict:
    tab = pd.read_csv(FE / "nihai_model_karsilastirmasi.csv")
    cls = pd.read_csv(FE / "nihai_sinif_metrikleri.csv")
    sel = json.loads((DCR / "g78_nihai_secim.json").read_text(encoding="utf-8"))
    comp = json.loads((DCR / "g72_tamamlayicilik.json").read_text(encoding="utf-8"))
    neu = json.loads((DCR / "g74_notr_analizi.json").read_text(encoding="utf-8"))
    inv = json.loads((FE / "g79_envanter_ozeti.json").read_text(encoding="utf-8"))
    val = tab[tab["bölüm"] == "validation"].copy()
    rows = []
    for _, r in val.sort_values("macro_f1", ascending=False).iterrows():
        c = cls[(cls["model"] == r["model"]) & (cls["bölüm"] == "validation")].set_index("sınıf")
        rows.append({"model": r["model"], "macro_f1": r["macro_f1"], "macro_f1_ci95": r["macro_f1_ci95"],
                     "accuracy": r["accuracy"], "macro_recall": r["macro_recall"], "ece": r["ece"],
                     "f1_Olumsuz": c.loc["Olumsuz", "f1"], "f1_Nötr": c.loc["Nötr", "f1"], "f1_Olumlu": c.loc["Olumlu", "f1"],
                     "precision_Nötr": c.loc["Nötr", "precision"], "recall_Nötr": c.loc["Nötr", "recall"],
                     "göreli_maliyet": r["göreli_çıkarım_maliyeti_BERTbase"]})
    t = tab[tab["bölüm"] != "validation"].iloc[0]
    best = rows[0]
    promo = sel["terfi_denetimi"].get(best["model"], {})
    all_wrong = comp["kâhin_teşhis_val"]["hepsi_yanlış_pay"]["Nötr"]
    corr = pd.DataFrame(comp["hata_korelasyonu_val"]).loc[lambda d: d.columns]
    off = corr.to_numpy()[~np.eye(len(corr), dtype=bool)]
    out = {
        "uyarı": "Adaylar validation'da; T02 test değeri ayrı ve yalnız T02 için. Validation model seçiminde kullanıldı.",
        "t02_test": {"macro_f1": float(t["macro_f1"]), "accuracy": float(t["accuracy"]), "macro_recall": float(t["macro_recall"])},
        "en_iyi_validation": {**best, "vs_T02": promo.get("vs_T02"), "terfi": bool(promo.get("eligible", False))},
        "karşılaştırma_validation": rows,
        "nötr_hiçbir_modelin_bilemediği_pay_val": all_wrong,
        "hata_korelasyonu_aralığı_val": [round(float(off.min()), 3), round(float(off.max()), 3)],
        "taban_oranı": neu["taban_oranı"]["yorum"],
        "gerçek_deney_sayısı": inv["gerçek_deney_sayısı"],
        "karar": sel["karar"],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("t02_test", "nötr_hiçbir_modelin_bilemediği_pay_val",
                                          "hata_korelasyonu_aralığı_val", "gerçek_deney_sayısı", "karar")}, ensure_ascii=False))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
