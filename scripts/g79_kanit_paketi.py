"""G79 — tüm projenin deney envanteri ve akademik grafikleri (yalnız mevcut, gerçek sonuç dosyalarından).

Çıktılar:
- ``reports/final_evidence/tum_deneyler_envanteri.csv``
- ``reports/final_evidence/g79_envanter_ozeti.json`` (durum sayıları; şişirme yok — tek model yeniden değerlendirmeleri,
  yinelenen koşular ve türetilmiş satırlar sayılmaz)
- ``reports/figures/final_g78/*.png`` (G78 grafikleriyle aynı klasör)

Kurallar: validation ve test aynı eğride birleştirilmez; her değer kaynağıyla birlikte yazılır; değer bilinmiyorsa boş
bırakılır (uydurulmaz).
"""

from __future__ import annotations

import json
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sentimenttr import config  # noqa: E402
from sentimenttr.visual_style import SENTIMENT_COLORS, apply_matplotlib_style  # noqa: E402

ROOT = config.PROJECT_ROOT
MET = ROOT / "reports" / "metrics"
DCR = ROOT / "reports" / "data_centric_research"
FE = ROOT / "reports" / "final_evidence"
FIG = ROOT / "reports" / "figures" / "final_g78"
COLS = ["kimlik", "aşama", "aile", "yöntem", "model_temsil", "tohum", "durum", "artefakt_durumu", "değerlendirme_kümesi",
        "macro_f1", "accuracy", "f1_Nötr", "f1_Olumsuz", "eğitim_süresi_dk", "sayılır", "kaynak", "not"]
ROWS: list[dict] = []


def add(**kw):
    r = {c: kw.get(c, "") for c in COLS}
    r["sayılır"] = kw.get("sayılır", True)
    ROWS.append(r)


def j(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classic():
    seen = set()
    for f, stage_default in (("baseline_comparison.csv", "G08 taban"), ("optimization_comparison.csv", None),
                             ("advanced_comparison.csv", None)):
        d = pd.read_csv(MET / f)
        idc = "experiment_id" if "experiment_id" in d else "candidate_id"
        for _, r in d.iterrows():
            k = r[idc]
            if k in seen:
                continue
            seen.add(k)
            sub = r.get("stage", None)
            main = "G09.1" if str(k).startswith("G091") else "G09" if str(k).startswith("G09") else "G08"
            stage = stage_default if not isinstance(sub, str) else f"{main} ({sub})"
            add(kimlik=k, aşama=stage, aile="klasik (TF-IDF / sözlük)", yöntem=r.get("description", r.get("classifier", "")),
                model_temsil=r.get("representation", "TF-IDF"), tohum=42, durum="gerçekten eğitildi",
                artefakt_durumu="metrik dosyası", değerlendirme_kümesi="validation",
                macro_f1=round(r["macro_f1"], 4), accuracy=round(r["accuracy"], 4), f1_Nötr=round(r["f1_Nötr"], 4),
                f1_Olumsuz=round(r["f1_Olumsuz"], 4),
                eğitim_süresi_dk=round(r["train_seconds"] / 60, 2) if pd.notna(r.get("train_seconds")) else "",
                kaynak=f"reports/metrics/{f}")
    # G09.1 — docs/gelismis_modeller.md tablosu
    for line in (ROOT / "docs" / "gelismis_modeller.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| (G091-0\d\d) \| ([^|]+) \| \**([0-9,]+)\** \| \**([0-9,]+)\** \| ([0-9,]+) \| \**([0-9,]+)\** \|", line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            f = lambda s: float(s.replace(",", "."))  # noqa: E731
            add(kimlik=m.group(1), aşama="G09.1", aile="klasik / gömme", yöntem=m.group(2).strip(), tohum=42,
                durum="gerçekten eğitildi", artefakt_durumu="belge tablosu", değerlendirme_kümesi="validation",
                accuracy=f(m.group(3)), macro_f1=f(m.group(4)), f1_Olumsuz=f(m.group(5)), f1_Nötr=f(m.group(6)),
                kaynak="docs/gelismis_modeller.md")
    return seen


def transformers():
    d = pd.read_csv(MET / "transformer_comparison.csv")
    for _, r in d[d["grup"] == "G09.2"].iterrows():
        k = r["aday"]
        add(kimlik=k, aşama="G09.2", aile="transformer ince ayar" if not k.startswith("T04") else "füzyon",
            yöntem=r["açıklama"], model_temsil="BERTurk-base (cased)", tohum=42,
            durum="gerçekten eğitildi" if not k.startswith("T04") else "gerçekten eğitildi (füzyon, eğitim yok)",
            artefakt_durumu="mevcut (artifacts/models/g092)" if k in ("T01", "T02") else "metrik dosyası",
            değerlendirme_kümesi="validation (ham)", macro_f1=round(r["macro_f1"], 4), accuracy=round(r["accuracy"], 4),
            f1_Nötr=round(r["f1_Nötr"], 4), f1_Olumsuz=round(r["f1_Olumsuz"], 4), kaynak="reports/metrics/transformer_comparison.csv",
            not_="" if k != "T02" else "üretim modeli")
    t = j(MET / "final_test_evaluation.json")["final_model"]
    add(kimlik="T02-TEST", aşama="G10", aile="bağımsız test", yöntem="T02 dondurulmuş, test bir kez",
        model_temsil="BERTurk-base", tohum=42, durum="test değerlendirmesi (yeni eğitim değil)",
        artefakt_durumu="mevcut", değerlendirme_kümesi="test", macro_f1=round(t["macro_f1"], 4),
        accuracy=round(t["accuracy"], 4), f1_Nötr=round(t["per_class"]["Nötr"]["f1"], 4),
        f1_Olumsuz=round(t["per_class"]["Olumsuz"]["f1"], 4), sayılır=False,
        kaynak="reports/metrics/final_test_evaluation.json")
    g = j(MET / "g21_model_gelistirme.json")
    durations = {"G21-R43": 283, "G21-R44": 250, "G21-MT": 280}
    for name, v in g["recipe_seeds"]["runs"].items():
        if name.startswith("T02"):
            continue
        k = name.split(" ")[0]
        vv = v
        add(kimlik=k, aşama="G21", aile="transformer ince ayar (tohum)", yöntem=name, model_temsil="BERTurk-base",
            tohum=int(re.search(r"tohum (\d+)", name).group(1)), durum="gerçekten eğitildi",
            artefakt_durumu="mevcut (artifacts/models/g21)", değerlendirme_kümesi="validation (ham)",
            macro_f1=vv["macro_f1"], accuracy=vv["accuracy"], f1_Nötr=vv["f1_Nötr"], f1_Olumsuz=vv["f1_Olumsuz"],
            eğitim_süresi_dk=durations.get(k, ""), kaynak="reports/metrics/g21_model_gelistirme.json")
    for name, v in g["candidates"].items():
        k = name.split(" ")[0]
        vv = v["validation"]
        trained = k == "G21-MT"
        add(kimlik=k, aşama="G21", aile="transformer çok görevli" if trained else "topluluk / karar kuralı",
            yöntem=name, model_temsil="BERTurk-base", tohum=42, durum="gerçekten eğitildi" if trained else
            "eğitim yok (türetilmiş)", artefakt_durumu="mevcut" if trained else "metrik dosyası",
            değerlendirme_kümesi="validation", macro_f1=vv["macro_f1"], accuracy=vv["accuracy"], f1_Nötr=vv["f1_Nötr"],
            f1_Olumsuz=vv["f1_Olumsuz"], eğitim_süresi_dk=durations.get(k, ""), sayılır=True,
            kaynak="reports/metrics/g21_model_gelistirme.json")


def g37():
    d = pd.read_csv(ROOT / "reports" / "g37_kurtarma" / "g37_kosu_ozeti.csv")
    fam = {"A": "referans", "P": "metin görünümü", "B": "dengeleme", "C": "kayıp fonksiyonu", "D": "kodlayıcı",
           "E": "ince ayar tekniği", "F": "hiyerarşik", "G": "sıralı / çok görevli", "H": "karşıtlıklı öğrenme",
           "I": "gürültü / veri merkezli"}
    for _, r in d.iterrows():
        st = {"pilot": "pilot eğitim", "tam": "gerçekten eğitildi", "tohum": "gerçekten eğitildi (tohum tekrarı)"}[r["asama"]]
        add(kimlik=f"G37-{r['kosu']}", aşama="G37 (Colab GPU)", aile=fam.get(r["deney"][0], "?"), yöntem=r["aciklama"],
            model_temsil="BERTurk ailesi / D: farklı kodlayıcı", tohum=43 if "S43" in r["kosu"] else 44 if "S44" in r["kosu"] else 42,
            durum=st, artefakt_durumu="KAYIP — yalnız özet metrik kurtarıldı (defter çıktısı)",
            değerlendirme_kümesi="validation (dev ofsetli)", macro_f1=r["val_macro_f1"], f1_Nötr=r["val_f1_Notr"],
            f1_Olumsuz=r["val_f1_Olumsuz"], eğitim_süresi_dk=r["sure_dk"], kaynak="reports/g37_kurtarma/g37_kosu_ozeti.csv")


def g56():
    rows = [("cRT, ağırlıksız LR, fit", 0.6789, 0.387), ("cRT, class_weight=balanced", 0.6820, 0.375),
            ("cRT, T02 güç ağırlığı p=0,5", 0.6839, 0.379), ("cRT, sınıf-dengeli örneklem", 0.6886, 0.387),
            ("Güvenilirlik ağırlıklı başlık (OOF şüpheli × 0,5)", 0.6882, 0.382),
            ("Nötr uzmanı (ikili LR) + T02 füzyonu (dev λ = 0)", 0.6937, 0.405), ("kNN (k = 32)", 0.6913, 0.403),
            ("T02 + kNN karışımı (dev λ = 0,5)", 0.6918, 0.406), ("Yalnız dev'de eğitilen başlık", 0.6283, 0.296)]
    for i, (m, f, n) in enumerate(rows, 1):
        add(kimlik=f"G56-{i:02d}", aşama="G56", aile="donmuş temsil üzerinde yeniden öğrenme", yöntem=m,
            model_temsil="T02 gömmeleri (donmuş)", tohum=42, durum="gerçekten eğitildi (CPU, başlık)",
            artefakt_durumu="metrik dosyası", değerlendirme_kümesi="validation (dev ofsetli)", macro_f1=f, f1_Nötr=n,
            kaynak="docs/g56_egitim_kok_neden_raporu.md §(tablo); reports/metrics/g56_temsil_analizi.json")


def g57():
    imp = j(MET / "g57_ice_aktarma.json")["runs"]
    arch = {"K1b": "Qwen3-0.6B + LoRA", "K2": "BERTurk-base + TAPT", "K2-S43": "BERTurk-base + TAPT", "K3": "XLM-R large"}
    meta = j(DCR / "g67_birlestirme_metin.json")["varyantlar"]
    for k, v in imp.items():
        vo = meta[f"tek:{k}"]["val_offset"]
        add(kimlik=f"G57-{k}", aşama="G57 (Colab GPU)", aile="transfer öğrenme", yöntem=arch[k], model_temsil=arch[k],
            tohum=43 if k.endswith("S43") else 42, durum="gerçekten eğitildi", artefakt_durumu="mevcut (artifacts/evaluation/g57/import)",
            değerlendirme_kümesi="validation (dev ofsetli)", macro_f1=vo["macro_f1"], accuracy=vo["accuracy"],
            f1_Nötr=vo["f1_Nötr"], f1_Olumsuz=vo["f1_Olumsuz"], eğitim_süresi_dk=v["train_min"],
            kaynak="reports/metrics/g57_ice_aktarma.json")
    add(kimlik="G57-K1", aşama="G57 (Colab GPU)", aile="transfer öğrenme", yöntem="Qwen3-1.7B + LoRA",
        model_temsil="Qwen3-1.7B", durum="başarısız oldu (gradyan denetimi yanlış negatifi → eğitilmedi; K1b'ye geçildi)",
        artefakt_durumu="yok", değerlendirme_kümesi="—", sayılır=False,
        kaynak="reports/data_centric_research/g59_g57_kurtarma.json",
        not_="G59'da hata düzeltildi (fp16 ilk adım NaN); G77'de yeniden eğitim gerekçesiz bulundu")
    add(kimlik="G57-K2-ORT", aşama="G57", aile="tohum ortalaması", yöntem="K2 + K2-S43 olasılık ortalaması",
        durum="eğitim yok (türetilmiş)", artefakt_durumu="yeniden hesaplandı", değerlendirme_kümesi="validation",
        macro_f1=0.6945, sayılır=False, kaynak="reports/data_centric_research/g59_g57_kurtarma.json")


def datacentric():
    log = [json.loads(l) for l in (DCR / "deney_kaydi.jsonl").read_text(encoding="utf-8").splitlines()]
    last: dict[str, dict] = {}
    for e in log:
        last[e["kimlik"]] = e  # yinelenen kimlikte son koşu geçerli (G73 ilk koşusu M9 eklenince yinelendi)
    for k, e in last.items():
        m = e["metrikler"]
        if k.startswith(("F_tek:", "F_metintek:", "F_baglamtek:")):
            new = k.endswith((":LEX", ":URUN", ":LEXU"))
            if not new:
                continue  # mevcut modelin yeniden değerlendirmesi — deney sayılmaz, envantere girmez
        if k.startswith("F_metin") and not k.endswith(("+LEX", ":LEX")):
            continue  # G67 metin koşusu, ilk koşunun yinelemesi (yalnız LEX eklenen satırlar yeni)
        if k.startswith("F_baglam") and not any(t in k for t in ("URUN", "LEXU")):
            continue
        vo = m.get("val_offset") or {}
        dv = m.get("dev_cf") or {}
        if isinstance(dv, (int, float)):
            dv = {"macro_f1": dv}
        stage = ("G62 ön işleme" if k.startswith("B_") else "G67 tarama" if k.startswith(("A_", "C_", "D_")) else
                 "G63 etiket kalitesi" if k.startswith("G63") else "G73–G75 üst-düzey" if k.startswith("G73") else
                 "G67 seçici tahmin" if k.startswith("S_") else "G67/G68 birleştirme")
        mf = vo.get("macro_f1", dv.get("macro_f1", m.get("dev_cf_macro_f1", "")))
        add(kimlik=k, aşama=stage, aile=stage.split(" ", 1)[1], yöntem=e["hipotez"][:140],
            model_temsil=str(e["yapilandirma"].get("view", e["yapilandirma"].get("özellik", e["yapilandirma"].get("members", ""))))[:80],
            tohum=e.get("tohum", 42), durum="gerçekten eğitildi (CPU)" if not k.startswith(("F_", "G73", "S_")) else
            "gerçekten eğitildi (meta / birleştirici, CPU)" if not k.startswith("S_") else "analiz (eğri)",
            artefakt_durumu="tahmin dizileri artifacts/evaluation/datacentric (git dışı)",
            değerlendirme_kümesi="validation (bir kez) + dev çapraz uydurma" if vo else "dev (çapraz uydurma)",
            macro_f1=mf, accuracy=vo.get("accuracy", dv.get("accuracy", "")), f1_Nötr=vo.get("f1_Nötr", dv.get("f1_Nötr", "")),
            f1_Olumsuz=vo.get("f1_Olumsuz", dv.get("f1_Olumsuz", "")), eğitim_süresi_dk=round(e.get("sure_sn", 0) / 60, 2),
            sayılır=not k.startswith("S_"), kaynak="reports/data_centric_research/deney_kaydi.jsonl")


def g82():
    """G82 pilotları: donmuş T02 temsili üzerinde damıtma başlıkları (A) ve parça düzeyi birleştiriciler (B)."""
    path = FE / "g82_son_arastirma.json"
    if not path.exists():
        return
    for k, v in json.loads(path.read_text(encoding="utf-8"))["adaylar"].items():
        if v["aile"] == "referans":
            continue
        fam = "bilgi damıtma (donmuş T02 temsili)" if k.startswith("A") else "parça düzeyi duygu birleştirme"
        add(kimlik=f"G82-{k.split('_')[0]}", aşama="G82 insan doğrulamalı son araştırma", aile=fam,
            yöntem=f"{k}: {v['hipotez']}"[:140], model_temsil="T02 gömmeleri (donmuş)" if k.startswith("A") else
            "T02 parça logitleri + yığın", tohum=42,
            durum="gerçekten eğitildi (CPU, başlık)" if k.startswith("A") else "gerçekten eğitildi (meta / birleştirici, CPU)",
            artefakt_durumu="metrik dosyası", değerlendirme_kümesi="validation (bir kez) + dev çapraz uydurma",
            macro_f1=v["val_macro_f1"], f1_Nötr=v["val_f1_Nötr"], f1_Olumsuz=v["val_f1_Olumsuz"],
            eğitim_süresi_dk=round(v.get("sure_sn", 0) / 60, 2), kaynak="reports/final_evidence/g82_son_arastirma.json",
            not_=f"T02'ye fark {v['vs_T02']['fark']:+.4f}, GA {v['vs_T02']['ga95']}, Holm p {v['vs_T02']['p_holm']}")


def not_run():
    items = [
        ("NB05", "G34–G35", "05 defteri: 49 aday deney (Colab)", "kodlandı, eğitilmedi", "docs/g34_deney_envanteri.md"),
        ("SMOKE-G35", "G35", "05 defteri duman testi (küçük model, CPU)", "yalnızca smoke test", "reports/metrics/g35_duman_testi.json"),
        ("SMOKE-G37", "G37", "06 defteri yerel uçtan uca doğrulama (rastgele küçük model)", "yalnızca smoke test", "reports/metrics/g37_duman_testi.json"),
        ("SMOKE-G57", "G57", "07 defteri SMOKE_TEST profili (CPU)", "yalnızca smoke test", "reports/metrics/g57_duman_testi.json"),
        ("G37-ZIP", "G37", "EXTENDED_RESEARCH sonuç ZIP'i (ağırlıklar, logitler)", "artefaktı kayboldu (özet kısmen kurtarıldı)", "reports/g37_kurtarma/envanter.json"),
        ("RED-1", "G37", "Co-teaching, OHEM, OOF yığınlama (transformer), SWA, sınırsız Optuna", "araştırıldı, uygulanmadı", "docs/g37_sonuc_raporu.md"),
        ("RED-2", "G57", "3B+ kod çözücüler, zorunlu QLoRA, mmBERT", "araştırıldı, uygulanmadı", "docs/g57_transfer_teknik_rapor.md"),
        ("RED-3", "G60", "LLM ile etiket üretimi (MDPI 2026 yaklaşımı)", "araştırıldı, uygulanmadı (kural dışı)", "reports/data_centric_research/g60_literatur_matrisi.csv"),
        ("RED-4", "G69/G77", "Defter 08 / Qwen3-1.7B tam eğitim", "araştırıldı, uygulanmadı (kanıt yok)", "docs/g71_g80_final_optimizasyon_ve_teknik_kapanis.md"),
        ("RED-5", "G75", "Etiket düzeltmeli yeniden eğitim", "araştırıldı, uygulanmadı (insan etiketi ve sahip onayı gerekir)", "docs/g71_g80_final_optimizasyon_ve_teknik_kapanis.md"),
        ("G81-A60", "G81", "A60 insan doğrulaması (60 kayıt, tek değerlendirici, YZ danışmanlı) ve analizi; eğitim yok",
         "insan doğrulama analizi (model eğitimi değil)", "reports/final_evidence/g81_insan_dogrulamasi.json"),
        ("RED-6", "G82", "Fit üzerinde çapraz uydurulmuş çok öğretmenli tam damıtma (GPU, öğretmenlerin k-kat yeniden eğitimi)",
         "araştırıldı, uygulanmadı (pilot kanıt yok; sahip onayı gerekir)", "docs/g82_insan_dogrulamali_son_arastirma.md"),
    ]
    for k, s, m, d, src in items:
        add(kimlik=k, aşama=s, aile="—", yöntem=m, durum=d, artefakt_durumu="—", değerlendirme_kümesi="—", sayılır=False,
            kaynak=src)


def build() -> pd.DataFrame:
    classic()
    transformers()
    g37()
    g56()
    g57()
    datacentric()
    g82()
    not_run()
    for r in ROWS:
        if "not_" in r:
            r["not"] = r.pop("not_")
    df = pd.DataFrame(ROWS)[COLS]
    df.to_csv(FE / "tum_deneyler_envanteri.csv", index=False, encoding="utf-8")
    counted = df[df["sayılır"] == True]  # noqa: E712
    summ = {"toplam_satır": int(len(df)), "gerçek_deney_sayısı": int(len(counted)),
            "durum_sayıları": df["durum"].value_counts().to_dict(),
            "aşama_başına_gerçek_deney": counted["aşama"].value_counts().to_dict(),
            "sayım_kuralı": "Sayılır = gerçekten uydurulmuş/eğitilmiş ve değerlendirilmiş ayrı yapılandırma. Mevcut "
                            "modelin yeniden değerlendirmesi, yinelenen koşular, test ölçümü, türetilmiş ortalama ve "
                            "eğri analizleri sayılmaz. Kodlanmış/araştırılmış/smoke satırları sayılmaz."}
    (FE / "g79_envanter_ozeti.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return df


# ================================================================================================ grafikler


def figures(df: pd.DataFrame):
    apply_matplotlib_style()
    FIG.mkdir(parents=True, exist_ok=True)
    # 1) Macro-F1 ve Accuracy gelişimi — her aşamanın en iyi VALIDATION sonucu; test ayrı panel
    stages = [("G08\nTF-IDF taban", "G08"), ("G09\nTF-IDF topluluk", "G09"), ("G09.1\ngömme/hiyerarşi", "G09.1"),
              ("G09.2\nBERTurk T02", "G09.2"), ("G21\ntohum/çok görev", "G21"), ("G37\nBERTurk varyant", "G37 (Colab GPU)"),
              ("G56\ndonmuş temsil", "G56"), ("G57\ntransfer", "G57 (Colab GPU)"), ("G67\nbirleştirme", "G67/G68 birleştirme"),
              ("G73\nüst-düzey", "G73–G75 üst-düzey")]
    val = df[df["değerlendirme_kümesi"].astype(str).str.startswith("validation")].copy()
    val["macro_f1"] = pd.to_numeric(val["macro_f1"], errors="coerce")
    val["accuracy"] = pd.to_numeric(val["accuracy"], errors="coerce")
    pts = []
    for lab, s in stages:
        sub = val[val["aşama"].astype(str).str.startswith(s)]
        if s == "G08":
            sub = val[val["aşama"].astype(str).str.contains("G08")]
        if s == "G09":
            sub = val[val["aşama"].astype(str).str.match(r"^G09(?![.0-9])")]
        if sub["macro_f1"].notna().any():
            b = sub.loc[sub["macro_f1"].idxmax()]
            pts.append((lab, b["macro_f1"], sub["accuracy"].max() if sub["accuracy"].notna().any() else np.nan, b["kimlik"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [5, 1]})
    x = np.arange(len(pts))
    a1.plot(x, [p[1] for p in pts], marker="o", color="#1757ac", label="en iyi validation Macro-F1")
    for i, p in enumerate(pts):
        lab = re.sub(r"^(F_metin|G73_)", "", str(p[3])).replace("yığın:3sınıf+MT5+LEX", "yığın+MT5+LEX")[:22]
        a1.annotate(f"{p[1]:.4f}".replace(".", ",") + f"\n{lab}", (i, p[1]), fontsize=7, ha="center",
                    xytext=(0, 8 + 14 * (i % 2)), textcoords="offset points")
    a1.axhline(0.85, color="#d9483b", ls=":", lw=1)
    a1.text(0, 0.852, "araştırma hedefi 0,85 (ulaşılmadı)", fontsize=8, color="#d9483b")
    a1.set_xticks(x, [p[0] for p in pts], fontsize=8)
    a1.set_ylim(0.55, 0.88)
    a1.set_ylabel("Macro-F1 (validation)")
    a1.set_title("Aşamalara göre en iyi validation Macro-F1 (her aşamanın kendi karar kuralıyla)")
    a1.grid(alpha=0.3)
    t = df[df["kimlik"] == "T02-TEST"].iloc[0]
    a2.bar(["T02\ntest"], [float(t["macro_f1"])], color="#8b919a")
    a2.text(0, float(t["macro_f1"]) + 0.005, f"{float(t['macro_f1']):.4f}".replace(".", ","), ha="center", fontsize=8)
    a2.set_ylim(0.55, 0.88)
    a2.set_title("Bağımsız test (ayrı)")
    fig.tight_layout()
    fig.savefig(FIG / "macro_f1_gelisimi.png", dpi=150)
    plt.close(fig)
    acc = [(p[0], p[2]) for p in pts if not np.isnan(p[2])]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(acc)), [a[1] for a in acc], marker="o", color="#0f8a5f")
    ax.set_xticks(range(len(acc)), [a[0] for a in acc], fontsize=8)
    ax.set_ylabel("Accuracy (validation, aşamanın en iyisi)")
    ax.set_title("Accuracy gelişimi — Olumlu baskın sınıf nedeniyle 0,90+ bandında; Macro-F1'den bağımsız yorumlanmalı")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_gelisimi.png", dpi=150)
    plt.close(fig)
    # 2) eğitim süresi – başarım (gerçek süreleri olan transformer koşuları)
    tt = df[pd.to_numeric(df["eğitim_süresi_dk"], errors="coerce").notna() & df["aşama"].astype(str).str.match(r"G37|G57|G21")].copy()
    tt = tt[tt["değerlendirme_kümesi"].astype(str).str.startswith("validation")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, c in (("G37", "#6aabf1"), ("G21", "#0e3d7e"), ("G57", "#d9483b")):
        sub = tt[tt["aşama"].astype(str).str.startswith(s)]
        ax.scatter(pd.to_numeric(sub["eğitim_süresi_dk"]), pd.to_numeric(sub["macro_f1"]), label=s, color=c, alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Eğitim süresi (dk, log; G21 CPU, G37/G57 Colab GPU)")
    ax.set_ylabel("Macro-F1 (validation)")
    ax.set_title("Eğitim süresi ve başarım — süre artışı Macro-F1'i 0,70 üstüne taşımadı")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "egitim_suresi_basarim.png", dpi=150)
    plt.close(fig)
    # 3) veri dengesizliği
    from sentimenttr.datacentric.veri import load_research_frames

    F = load_research_frames()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.26
    for j_, cn in enumerate(("Olumsuz", "Nötr", "Olumlu")):
        vals = [float((F[p]["label_id"] == j_).mean()) for p in ("fit", "dev", "val")]
        ax.bar(np.arange(3) + (j_ - 1) * w, vals, w, color=SENTIMENT_COLORS[cn], label=cn)
        for i, v in enumerate(vals):
            ax.text(i + (j_ - 1) * w, v + 0.01, f"%{100 * v:.1f}".replace(".", ","), ha="center", fontsize=7)
    ax.set_xticks(range(3), [f"{p}\n(n={len(F[p]):,})".replace(",", ".") for p in ("fit", "dev", "val")])
    ax.set_ylabel("Sınıf payı")
    ax.set_title("Sınıf dağılımı (validation/test dengelenmedi)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "veri_dengesizligi.png", dpi=150)
    plt.close(fig)
    # 4) etiket kalitesi
    cl = j(DCR / "g63_etiket_kalitesi.json")["confident_learning"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    ks = ["1★", "2★", "3★", "4★", "5★"]
    vs = [cl["yıldız"][k]["bayrak_payı"] for k in ks]
    a1.bar([k.replace("★", " yıldız") for k in ks], vs, color=["#d9483b", "#d9483b", "#8b919a", "#0f8a5f", "#0f8a5f"])
    for i, v in enumerate(vs):
        a1.text(i, v + 0.008, f"%{100 * v:.1f}".replace(".", ","), ha="center", fontsize=8)
    a1.set_ylabel("Confident Learning işaret payı (fit, OOF)")
    a1.set_title("Yıldıza göre olası etiket sorunu payı")
    cs = ["Olumsuz", "Nötr", "Olumlu"]
    vc = [cl["sınıf"][c]["pay"] for c in cs]
    a2.bar(cs, vc, color=[SENTIMENT_COLORS[c] for c in cs])
    for i, v in enumerate(vc):
        a2.text(i, v + 0.008, f"%{100 * v:.1f}".replace(".", ","), ha="center", fontsize=8)
    a2.set_title("Sınıfa göre işaret payı")
    fig.suptitle("G63 etiket kalitesi — işaret ≠ kesin hata; insan doğrulaması: G81 A60 (n = 60, tek değerlendirici)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "etiket_kalitesi.png", dpi=150)
    plt.close(fig)
    # 5) başarısız yöntemler: G37 aileleri (A00 pilotuna göre) + G56 + G73 (T02'ye göre)
    g37d = pd.read_csv(ROOT / "reports" / "g37_kurtarma" / "g37_kosu_ozeti.csv")
    pil = g37d[g37d["asama"] == "pilot"]
    ref = float(pil[pil["deney"] == "A00"]["val_macro_f1"].iloc[0])
    famd = pil.assign(aile=pil["deney"].str[0]).groupby("aile")["val_macro_f1"].max() - ref
    labels = {"P": "G37 metin görünümü", "B": "G37 dengeleme", "C": "G37 kayıp", "D": "G37 kodlayıcı", "E": "G37 ince ayar",
              "F": "G37 hiyerarşik", "G": "G37 sıralı", "H": "G37 SupCon", "I": "G37 gürültü"}
    items = [(labels[k], v, "#6aabf1") for k, v in famd.items() if k in labels]
    meta = j(DCR / "g73_g75_meta.json")["adaylar"]
    for k, v in meta.items():
        items.append(("G73 " + k.split("_", 1)[1].replace("_", " ")[:28], v["vs_T02"]["diff"], "#2370cd"))
    for lab, f in (("G56 cRT dengeli örneklem", 0.6886), ("G56 güvenilirlik başlığı", 0.6882), ("G56 kNN", 0.6913)):
        items.append((lab, f - 0.6938, "#0e3d7e"))
    items.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh([i[0] for i in items], [i[1] for i in items], color=[i[2] for i in items])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Δ Macro-F1 (validation) — G37: aile en iyi pilotu − A00 pilotu; G56/G73: − T02")
    ax.set_title("Denenen yöntemlerin validation kazancı — hiçbiri anlamlı değil\n(G37 çubukları aile içinde "
                 "validation'da seçilen en iyi pilottur → iyimser; A00 tohum yayılımı ≈ 0,004)", fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#6aabf1", label="G37 (BERTurk varyantları, A00'a göre)"),
                       Patch(color="#2370cd", label="G73 üst-düzey (T02'ye göre)"),
                       Patch(color="#0e3d7e", label="G56 donmuş temsil (T02'ye göre)")], fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "yontem_kazanclari.png", dpi=150)
    plt.close(fig)
    # 6) ablasyon: ön işleme görünümleri (dev) + G74 ölçekleme ablasyonu
    tar = j(DCR / "g67_tarama_ozeti.json")
    views = {k[2:]: v["dev_cf_macro_f1"] for k, v in tar.items() if k.startswith("B_")}
    abl = {k: v["dev_cf_macro_f1_dış_katta_en_iyi_C"] for k, v in j(DCR / "g74_notr_analizi.json")["ölçekleme_ablasyonu_dev"].items()
           if isinstance(v, dict)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    ks = sorted(views, key=lambda s: int(s[1:]))
    a1.bar(ks, [views[k] for k in ks], color="#338ced")
    a1.axhline(views["P0"], color="#999", ls="--", lw=1, label="P0 (özgün)")
    a1.set_ylim(min(views.values()) - 0.01, max(views.values()) + 0.01)
    a1.set_title("G62 ön işleme ablasyonu (TF-IDF, dev çapraz uydurma)")
    a1.set_ylabel("Macro-F1 (dev)")
    a1.legend(fontsize=8)
    a2.barh(list(abl), list(abl.values()), color="#1757ac")
    a2.set_xlim(min(abl.values()) - 0.005, max(abl.values()) + 0.003)
    a2.set_title("G74 ölçekleme × özellik ablasyonu (meta-model, dev)")
    a2.set_xlabel("Macro-F1 (dev; C dış katta — göreli)")
    fig.tight_layout()
    fig.savefig(FIG / "ablasyon.png", dpi=150)
    plt.close(fig)
    # 7) nihai seçim gerekçesi: T02'ye göre Δ ve %95 GA + terfi denetimleri
    sel = j(DCR / "g78_nihai_secim.json")["terfi_denetimi"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (k, v) in enumerate(sel.items()):
        lo, hi = v["vs_T02"]["ci95"]
        ax.plot([lo, hi], [i, i], color="#1757ac", lw=3)
        ax.plot(v["vs_T02"]["diff"], i, "o", color="#0e3d7e")
        ax.text(hi + 0.001, i, f"p_holm={v['vs_T02']['p_holm']:.2f} · terfi: {'evet' if v['eligible'] else 'hayır'}".replace(".", ","),
                va="center", fontsize=8)
    ax.axvline(0, color="#d9483b", lw=1)
    ax.set_yticks(range(len(sel)), [k.replace("_", " ") for k in sel])
    ax.set_xlabel("Δ Macro-F1 (aday − T02), validation, eşleştirilmiş grup bootstrap %95 GA")
    ax.set_title("Nihai seçim: aralıklar sıfırı içeriyor → T02 korunur")
    ax.set_xlim(-0.012, 0.03)
    fig.tight_layout()
    fig.savefig(FIG / "nihai_secim_gerekcesi.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = build()
    figures(d)
