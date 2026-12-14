"""G61 — ham veri ve ETL adli incelemesi (yalnız okuma; train+validation; test satırları yüklenmez).

Önceki kanıtlarla örtüşmeyen ölçümler (ETL sayım uzlaşması ``etl_summary.json``'dan doğrulanır):

1. Sayım uzlaşması: ham 110.180 → Silver 106.304 (3.876 tam satır kopyası) → train 74.409 / val 15.949
2. Ham → clean_text bilgi kaybı: büyük harf, HTML varlığı, URL/e-posta maskesi, U+FFFD bozulması
3. Sınıf başına olgu yaygınlığı: olumsuzlama (sözcük/ek), karşıtlık bağlacı, ne…ne, koşul, emoji, ünlem, soru,
   harf tekrarı, yalnız rakam, Türkçe karaktersiz, Türkçe dışı/karışık dil, çok kısa (≤2 sözcük), kargo/paketleme/
   satıcı/fiyat/kalite ifadeleri
4. Uzunluk kovası × sınıf
5. Ürün düzeyi: ürün başına kayıt yoğunlaşması, şablon tekrarları (aynı metnin ≥5 farklı üründe görülmesi)
6. Normalleştirilmiş yakın kopya çakışması fit ↔ dev ↔ val (noktalama/boşluk/harf tekrarı normalize)

Çıktı: ``reports/data_centric_research/g61_veri_adli.json`` + ``grafikler/g61_*.png``
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.datacentric import onisleme as O
from sentimenttr.datacentric.veri import LABELS, load_research_frames

OUT = config.PROJECT_ROOT / "reports" / "data_centric_research"
FIG = OUT / "grafikler"

ASPECTS = {
    "kargo_teslimat": r"\bkargo|teslimat|teslim|kurye|geç geldi|hızlı geldi|erken geldi",
    "paketleme": r"paket|ambalaj|kutu|koli|sarılı",
    "satıcı": r"satıcı|mağaza|firma|müşteri hizmet",
    "fiyat": r"fiyat|ucuz|pahalı|indirim|para(?:sına|yı)|fiyat/performans|f/p",
    "kalite": r"kalite|sağlam|dayanıklı|kumaş|malzeme|orijinal|sahte",
    "beden_boyut": r"beden|kalıp|dar\b|bol\b|büyük geldi|küçük geldi|numara",
}
PHENOM = {
    "olumsuzlama_sözcük": lambda s: bool(re.search(r"\b(değil|degil|yok|hiç|hic|asla)\b", s)),
    "olumsuzlama_eki": lambda s: any(O._NEG_SUFFIX.match(w) for w in re.findall(r"\w+", s)),
    "karşıtlık_bağlacı": lambda s: any(f" {c} " in f" {s} " for c in O.CONTRAST),
    "ne_ne_yapısı": lambda s: bool(re.search(r"\bne\b.+\bne\b", s)),
    "koşul": lambda s: bool(re.search(r"\w+(s[ae]|s[ae]ydı|s[ae]m)\b", s)) and " ise " not in s,
    "emoji": lambda s: bool(O._EMOJI_RE.search(s)),
    "ünlem_2+": lambda s: "!!" in s,
    "soru": lambda s: "?" in s,
    "harf_tekrarı": lambda s: bool(O._REPEAT.search(s)),
    "yalnız_rakam/simge": lambda s: not re.search(r"[^\W\d_]", s),
    "türkçe_karaktersiz_3+sözcük": lambda s: not re.search(r"[çğıöşü]", s) and len(s.split()) >= 3,
    "çok_kısa_≤2sözcük": lambda s: len(s.split()) <= 2,
    "latin_dışı/İngilizce_ipucu": lambda s: bool(re.search(r"\b(the|very|good|bad|product|nice|and)\b", s)),
}


def norm_key(s: str) -> str:
    t = O._rep(O.p2(s)).replace("<UZAT>", "")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    F = load_research_frames()
    df = pd.concat([F["fit"].assign(bolum="fit"), F["dev"].assign(bolum="dev"), F["val"].assign(bolum="val")],
                   ignore_index=True)
    etl = json.loads((config.METRICS_DIR / "etl_summary.json").read_text(encoding="utf-8"))
    acc = etl["sql_analytics"]["bronze_silver_accounting"]
    recon = {"ham_bronze": acc["bronze_record_count"], "silver": acc["silver_record_count"],
             "tam_satır_kopyası_çıkarılan": acc["exact_duplicate_rows_removed"],
             "diğer_çıkarılan": acc["other_removed_record_count"],
             "bu_incelemede_train+val": len(df), "uzlaşma_tamam": acc["bronze_record_count"] - acc["exact_duplicate_rows_removed"]
             == acc["silver_record_count"]}
    raw = df["raw_text"]
    loss = {
        "büyük_harf_içeren_ham_kayıt_payı": round(float(raw.str.contains(r"[A-ZÇĞİÖŞÜ]").mean()), 4),
        "TAMAMI_BÜYÜK_sözcük_içeren_pay": round(float(raw.str.contains(r"\b[A-ZÇĞİÖŞÜ]{3,}\b").mean()), 4),
        "html_varlık_kaydı": int(raw.str.contains(r"&(?:amp|lt|gt|quot|#\d+);").sum()),
        "html_etiket_kaydı": int(raw.str.contains(r"<[a-zA-Z/][^>]*>").sum()),
        "url_kaydı": int(raw.str.contains(r"https?://|www\.").sum()),
        "U+FFFD_bozuk_karakter_kaydı": int(raw.str.contains("�").sum()),
        "not": "clean_text küçük harfe çevrilir; harf korunmuş görünüm (cased_masked) G37'den beri araştırmada mevcuttur.",
    }
    low = df["cased_masked"].map(O.tr_lower)
    prev = {}
    for name, fn in PHENOM.items():
        hit = low.map(fn)
        prev[name] = {c: round(float(hit[df["label_id"] == i].mean()), 4) for i, c in enumerate(LABELS)}
    for name, pat in ASPECTS.items():
        hit = low.str.contains(pat, regex=True)
        prev[f"yön:{name}"] = {c: round(float(hit[df["label_id"] == i].mean()), 4) for i, c in enumerate(LABELS)}
    nw = low.str.split().str.len()
    bins = pd.cut(nw, [0, 2, 5, 10, 20, 40, 1000], labels=["1–2", "3–5", "6–10", "11–20", "21–40", "41+"])
    length = pd.crosstab(bins, df["label_id"].map(dict(enumerate(LABELS))), normalize="columns").round(4)
    nötr_by_len = pd.crosstab(bins, df["label_id"].map(dict(enumerate(LABELS))), normalize="index").round(4)
    # ürün düzeyi
    fit = F["fit"]
    pc = fit.groupby("product_id").size()
    keys = df["cased_masked"].map(norm_key)
    df["k"] = keys
    multi_prod = df.groupby("k")["product_id"].nunique()
    templ = multi_prod[multi_prod >= 5]
    templ_records = df[df["k"].isin(templ.index)]
    templates = {"≥5_üründe_görülen_metin_anahtarı": int(len(templ)), "bu_anahtarlı_kayıt": int(len(templ_records)),
                 "sınıf_dağılımı": templ_records["label_id"].map(dict(enumerate(LABELS))).value_counts(normalize=True).round(4).to_dict(),
                 "en_sık_10_anahtar_uzunluğu_sözcük": [len(k.split()) for k in templ.sort_values(ascending=False).index[:10]]}
    product = {"fit_ürün": int(fit["product_id"].nunique()), "ürün_başına_kayıt_medyan": float(pc.median()),
               "en_büyük_10_ürün_payı": round(float(pc.sort_values(ascending=False).head(10).sum() / len(fit)), 4),
               "val_kayıtlarının_ürünü_fitte_görülmüş_payı": round(float(F["val"]["product_id"].isin(set(fit["product_id"])).mean()), 4),
               "not": "Özgün bölümleme metin grubuna göre yapıldı, ürüne göre değil; ürün bağlamı kullanan her model ürün "
                      "ezberleyebilir — ürün-ayrık iç bölümde ayrıca ölçülmelidir (G65)."}
    # yakın kopya çakışması
    sets = {b: set(df.loc[df["bolum"] == b, "k"]) for b in ("fit", "dev", "val")}
    near = {}
    for a, b in (("fit", "dev"), ("fit", "val"), ("dev", "val")):
        sb = df[df["bolum"] == b]
        hit = sb["k"].isin(sets[a])
        near[f"{b}_kayıtlarının_{a}_ile_normal_anahtar_paylaşan_payı"] = round(float(hit.mean()), 4)
        near[f"{b}_paylaşan_kayıt_sınıf_payı"] = {c: round(float(hit[sb["label_id"] == i].mean()), 4) for i, c in enumerate(LABELS)}
        near[f"{b}_paylaşanların_ort_sözcük"] = round(float(sb.loc[hit, "k"].str.split().str.len().mean()), 2)
    near["yorum"] = ("Özgün bölümleme tam metin grubunu ayırır; normalleştirme sonrası paylaşılan anahtarların çoğu 1–3 "
                     "sözcüklük genel ifadelerdir (\"çok güzel\"). Bu, ezber değil dilin doğal tekrarıdır; yine de bu "
                     "kayıtlarda metin-yalnız en iyi karar çoğunluk etiketidir.")
    out = {"sayım_uzlaşması": recon, "etl_bilgi_kaybı": loss, "sınıf_başına_olgu_yaygınlığı": prev,
           "uzunluk_kovası_sınıf_içi_dağılım": length.to_dict(), "uzunluk_kovası_satır_dağılımı": nötr_by_len.to_dict(),
           "ürün": product, "şablon_tekrarları": templates, "normal_anahtar_çakışması": near,
           "kapsam": "train (fit+dev) + validation; test satırları yüklenmedi"}
    (OUT / "g61_veri_adli.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    # grafikler
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentimenttr.visual_style import SENTIMENT_COLORS as CLASS_COLORS

    pv = pd.DataFrame(prev).T
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(pv))
    for i, c in enumerate(LABELS):
        ax.barh(y + (i - 1) * 0.27, pv[c] * 100, 0.27, label=c, color=CLASS_COLORS.get(c))
    ax.set_yticks(y, pv.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("sınıf içindeki kayıt payı (%)")
    ax.set_title("G61 — Dilsel olgu ve konu yaygınlığı (train + validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "g61_olgu_yayginligi.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    nötr_by_len.plot(kind="bar", stacked=True, ax=ax, color=[CLASS_COLORS.get(c) for c in nötr_by_len.columns])
    ax.set_ylabel("uzunluk kovası içindeki pay")
    ax.set_xlabel("sözcük sayısı")
    ax.set_title("G61 — Uzunluğa göre sınıf dağılımı")
    fig.tight_layout()
    fig.savefig(FIG / "g61_uzunluk_sinif.png", dpi=130)
    plt.close(fig)
    print(json.dumps({k: out[k] for k in ("sayım_uzlaşması", "etl_bilgi_kaybı", "ürün", "şablon_tekrarları",
                                          "normal_anahtar_çakışması")}, ensure_ascii=False, indent=1, default=str))
    print(pv.to_string())


if __name__ == "__main__":
    main()
