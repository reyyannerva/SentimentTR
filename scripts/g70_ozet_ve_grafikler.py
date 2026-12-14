"""G70 — G58–G69 kanıtlarının tek özet dosyası (uygulama Model Laboratuvarı için) ve doğrulanmış grafikler.

Girdi: reports/data_centric_research/*.json (önceki betiklerin çıktıları). Yeni hesap yapmaz; yalnız toplar.
Çıktı: reports/metrics/g58_g70_ozet.json, reports/data_centric_research/karar_matrisi.csv, grafikler/g70_*.png
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sentimenttr import config

R = config.PROJECT_ROOT / "reports" / "data_centric_research"
FIG = R / "grafikler"


def j(name: str) -> dict:
    return json.loads((R / name).read_text(encoding="utf-8"))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rec, fus, ctx, sel, scr, lab, adli = (j("g59_g57_kurtarma.json"), j("g67_birlestirme_metin.json"),
                                          j("g67_birlestirme_baglam.json"), j("g67_baglam_secici.json"),
                                          j("g67_tarama_ozeti.json"), j("g63_etiket_kalitesi.json"), j("g61_veri_adli.json"))
    log = [json.loads(line) for line in (R / "deney_kaydi.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    names = {"tek:T02": "T02 (dağıtımdaki)", "tek:G21-R43": "G21-R43 (T02 tarifi, tohum 43)",
             "tek:K1b": "G57 K1b Qwen3-0,6B + LoRA", "tek:K2": "G57 K2 BERTurk + TAPT", "tek:K2-S43": "G57 K2 tohum 43",
             "tek:K3": "G57 K3 XLM-R large", "tek:LEX": "TF-IDF P4 (yerel, CPU)",
             "ortalama:çeşitli(T02,K2,K3,K1b)": "Ortalama: T02+K2+K3+K1b",
             "yığın:3sınıf+MT5+LEX": "Yığın: 8 transformer + MT5 + TF-IDF (en iyi)",
             "sıralı:MT5_beklenen_yıldız": "Sıralı karar: beklenen yıldız"}
    for k, label in names.items():
        v = fus["varyantlar"].get(k)
        if not v:
            continue
        vo = v["val_offset"]
        rows.append({"model": label, "anahtar": k, "val_macro_f1": vo["macro_f1"], "val_f1_Olumsuz": vo["f1_Olumsuz"],
                     "val_f1_Nötr": vo["f1_Nötr"], "val_f1_Olumlu": vo["f1_Olumlu"], "val_accuracy": vo["accuracy"],
                     "val_balanced_accuracy": vo.get("balanced_accuracy"), "val_P_Nötr": vo.get("precision_Nötr"),
                     "val_R_Nötr": vo.get("recall_Nötr"),
                     "Δ_T02": (v.get("vs_T02") or {}).get("diff", 0.0), "GA95": (v.get("vs_T02") or {}).get("ci95"),
                     "p_holm": (v.get("vs_T02") or {}).get("p_holm")})
    ctx_best = ctx["varyantlar"]["yığın:3sınıf+MT5+LEX+URUN+LEXU"]
    rows.append({"model": "Yığın + ürün bağlamı (ayrı görev)", "anahtar": "bağlam", "val_macro_f1": ctx_best["val_offset"]["macro_f1"],
                 "val_f1_Olumsuz": ctx_best["val_offset"]["f1_Olumsuz"], "val_f1_Nötr": ctx_best["val_offset"]["f1_Nötr"],
                 "val_f1_Olumlu": ctx_best["val_offset"]["f1_Olumlu"], "val_accuracy": ctx_best["val_offset"]["accuracy"],
                 "val_balanced_accuracy": ctx_best["val_offset"].get("balanced_accuracy"),
                 "val_P_Nötr": ctx_best["val_offset"].get("precision_Nötr"), "val_R_Nötr": ctx_best["val_offset"].get("recall_Nötr"),
                 "Δ_T02": ctx_best["vs_T02"]["diff"], "GA95": ctx_best["vs_T02"]["ci95"], "p_holm": ctx_best["vs_T02"]["p_holm"]})
    table = pd.DataFrame(rows)
    screening = [{"deney": k, **v} for k, v in scr.items() if not k.startswith("_")]
    train_sec = sum(e.get("sure_sn", 0) for e in log if e["kimlik"].startswith(("A_", "B_", "C_", "D_", "G63_")))
    hedef = {"Macro-F1": 0.85, "Nötr F1": 0.60}
    best = table.sort_values("val_macro_f1", ascending=False).iloc[0]
    decision = [
        {"yön": "G57 tek modelleri (Qwen3 LoRA, BERTurk+TAPT, XLM-R large)", "kanıt": "val −0,005 … −0,046; hiçbiri terfi ölçütünü sağlamadı", "karar": "reddedildi"},
        {"yön": "Çeşitli kodlayıcı yığını (8 model + MT5 + TF-IDF)", "kanıt": (f"val {best['val_macro_f1']:.4f} (Δ {best['Δ_T02']:+.4f}, %95 GA {best['GA95'][0]:+.4f} … "
                                                                f"{best['GA95'][1]:+.4f}, Holm p {best['p_holm']:.2f})").replace(".", ",").replace("-", "−"), "karar": "anlamlı değil; T02 korunur"},
        {"yön": "Ön işleme görünümleri P0–P11", "kanıt": "dev 0,638–0,665; en iyi P4 +0,008 (gürültü eşiği ≈0,015)", "karar": "transformer eğitimi gerekçesi yok"},
        {"yön": "Ürün bağlamı", "kanıt": "dev −0,008; ürün-ayrık −0,009; ürün adı tek başına 0,41", "karar": "reddedildi"},
        {"yön": "Dilsel özellikler", "kanıt": "dev −0,005", "karar": "reddedildi"},
        {"yön": "Gürültü-farkında ağırlık (CL)", "kanıt": "dev −0,002 … +0,001", "karar": "reddedildi"},
        {"yön": "Sıralı (beklenen yıldız) karar", "kanıt": "val −0,010", "karar": "reddedildi"},
        {"yön": "Seçici tahmin (genel güven eşiği)", "kanıt": "Nötr ilk reddedilir; kabul edilenlerde Macro-F1 düşer", "karar": "Macro-F1 için reddedildi"},
        {"yön": "İnsan etiketiyle görev yeniden tanımı", "kanıt": "yıldız→duygu vekilinin tavanı (G63, literatür)", "karar": "SAHİBİN ONAYI GEREKİR"},
        {"yön": "Yeni GPU defteri (08)", "kanıt": "taramada desteklenen aday yok", "karar": "hazırlanmadı (gerekçeli)"},
    ]
    pd.DataFrame(decision).to_csv(R / "karar_matrisi.csv", index=False, encoding="utf-8")
    summary = {
        "kapsam": "G58–G70 veri odaklı araştırma; tüm sayılar validation (daha önce incelenmiş geliştirme verisi) — test kullanılmadı",
        "t02_val_offset": fus["referans_T02_val_offset"], "karşılaştırma": table.to_dict(orient="records"),
        "en_iyi_ölçülen": {k: (float(best[k]) if isinstance(best[k], (int, float, np.floating)) else best[k]) for k in
                           ("model", "val_macro_f1", "val_f1_Nötr", "val_f1_Olumsuz", "val_accuracy", "Δ_T02", "GA95", "p_holm")},
        "hedef": hedef, "hedefe_ulaşıldı": False,
        "herhangi_biri_doğru_duyarlılık": fus["herhangi_biri_doğru_duyarlılık"],
        "tarama": screening, "seçici_tahmin": sel["seçici_tahmin"]["eğri"],
        "etiket_kalitesi": {"cl_sınıf": lab["confident_learning"]["sınıf"], "tekrarlı_metin_tavanı": lab["tekrarlı_metin_tavanı"],
                            "ağırlık_deneyi": {k: v["dev_cf"]["macro_f1"] for k, v in lab["ağırlık_deneyi_dev"].items()}},
        "veri": {"karşıtlık_bağlacı": adli["sınıf_başına_olgu_yaygınlığı"]["karşıtlık_bağlacı"],
                 "olumsuzlama_eki": adli["sınıf_başına_olgu_yaygınlığı"]["olumsuzlama_eki"]},
        "g57_kurtarma": rec["val_offset_tablosu"], "karar_matrisi": decision,
        "yerel_eğitim_süresi_dk": round(train_sec / 60, 1), "test_partition_accessed": False, "deployment_changed": False,
    }
    (config.METRICS_DIR / "g58_g70_ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                                         encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentimenttr.visual_style import SENTIMENT_COLORS as SC

    t = table.sort_values("val_macro_f1")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    y = np.arange(len(t))
    err = np.array([[max(0, r["Δ_T02"] - r["GA95"][0]), max(0, r["GA95"][1] - r["Δ_T02"])] if r["GA95"] else [0, 0]
                    for _, r in t.iterrows()]).T
    ax[0].barh(y, t["val_macro_f1"], color="#338ced", xerr=err, capsize=3)
    ax[0].axvline(fus["referans_T02_val_offset"]["macro_f1"], color="#555", ls="--", lw=1, label="T02")
    ax[0].axvline(0.85, color=SC["Olumsuz"], ls=":", lw=1.5, label="hedef 0,85")
    ax[0].set_xlim(0.6, 0.9)
    ax[0].set_yticks(y, t["model"], fontsize=8)
    ax[0].set_xlabel("validation Macro-F1 (dev ofsetli) · hata çubuğu: T02'ye fark %95 GA")
    ax[0].legend(fontsize=8)
    ax[1].barh(y - 0.2, t["val_f1_Nötr"], 0.4, color=SC["Nötr"], label="Nötr F1")
    ax[1].barh(y + 0.2, t["val_f1_Olumsuz"], 0.4, color=SC["Olumsuz"], label="Olumsuz F1")
    ax[1].axvline(0.60, color=SC["Nötr"], ls=":", lw=1.5, label="Nötr hedefi 0,60")
    ax[1].set_xlim(0.25, 0.9)
    ax[1].legend(fontsize=8)
    ax[1].set_xlabel("validation sınıf F1")
    fig.suptitle("G67 — Tüm adaylar validation'da (bir kez ölçüldü; test kullanılmadı)")
    fig.tight_layout()
    fig.savefig(FIG / "g70_aday_karsilastirma.png", dpi=130)
    plt.close(fig)
    s = pd.DataFrame([r for r in screening if "dev_cf_macro_f1" in r]).sort_values("dev_cf_macro_f1")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(s["deney"], s["dev_cf_macro_f1"], color="#6aabf1", label="Macro-F1")
    ax.barh(s["deney"], s["dev_cf_f1_Nötr"], color=SC["Nötr"], alpha=0.8, label="Nötr F1")
    base = scr["B_P2"]["dev_cf_macro_f1"]
    ax.axvspan(base - 0.015, base + 0.015, color="#999", alpha=0.15, label="P2 ± gürültü eşiği (0,015)")
    ax.set_xlabel("dev (çapraz uydurmalı ofset)")
    ax.set_title("G62/G65 — TF-IDF taraması (yalnız fit'te eğitim)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "g70_tarama.png", dpi=130)
    plt.close(fig)
    c = pd.DataFrame(sel["seçici_tahmin"]["eğri"])
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(c["val_kapsama"], c["val_macro_f1"], "o-", label="Macro-F1 (kabul edilenler)")
    ax.plot(c["val_kapsama"], c["val_f1_Nötr"], "s-", color=SC["Nötr"], label="Nötr F1 (kabul edilenler)")
    ax.plot(c["val_kapsama"], 1 - c["reddedilen_Nötr_payı"], "^--", color="#555", label="kabul edilen Nötr payı")
    ax.invert_xaxis()
    ax.set_xlabel("kapsama (eşik dev'de seçildi)")
    ax.set_title("Seçici tahmin: Nötr ilk reddedilen sınıftır")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "g70_secici_tahmin.png", dpi=130)
    plt.close(fig)
    print(table[["model", "val_macro_f1", "val_f1_Nötr", "val_f1_Olumsuz", "Δ_T02", "GA95"]].to_string(index=False))
    print("yerel eğitim dk:", summary["yerel_eğitim_süresi_dk"])


if __name__ == "__main__":
    main()
