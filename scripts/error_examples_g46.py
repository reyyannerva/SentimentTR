"""G46 — Etkin modelin (G092-T02) bağımsız test kümesindeki GERÇEK hatalarından gizlilik maskeli örnekler.

Test tahminleri (artifacts/evaluation/g10/test_predictions.parquet) yalnızca OKUNUR; model veya eşik bu örneklere göre
değiştirilmez. Her hata akışından (gerçek→tahmin) sabit tohumla 3 örnek seçilir (6 akış → 18 örnek). Etiketler/
"olası neden" insan yargısı DEĞİLDİR: yalnızca G11'deki otomatik düzenli ifade alt kümeleri işaretlenir.

Maskeleme: e-posta, URL, telefon/uzun rakam dizileri, @kullanıcı. Metin 180 karakterde kesilir; ürün adı yazılmaz.
Kullanım:  python scripts/error_examples_g46.py
Çıktı:     reports/final_evidence/hata_analizi/g46_gercek_hata_ornekleri.csv / .md
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_evidence" / "hata_analizi"
CLASSES = {0: "Olumsuz", 1: "Nötr", 2: "Olumlu"}
SEED, PER_FLOW = 46, 3

MASKS = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[E-POSTA]"), (re.compile(r"https?://\S+|www\.\S+"), "[URL]"),
         (re.compile(r"(?<!\w)@\w+"), "[KULLANICI]"), (re.compile(r"\+?\d[\d\s()-]{6,}\d"), "[NUMARA]")]
FLAGS = {"olumsuzluk": re.compile(r"\b(değil|yok|hiç|asla)\b|m[ıiuü]yor|m[ae]z\b|m[ae]d[ıi]", re.I),
         "zıtlık": re.compile(r"\b(ama|fakat|ancak|lakin|yalnız|sadece|ne var ki)\b", re.I),
         "emoji": re.compile("[\U0001F300-\U0001FAFF☀-➿]")}


def mask(text: str) -> str:
    for pattern, token in MASKS:
        text = pattern.sub(token, text)
    text = " ".join(text.split())
    return text if len(text) <= 180 else text[:177] + "…"


def main() -> int:
    preds = pd.read_parquet(ROOT / "artifacts" / "evaluation" / "g10" / "test_predictions.parquet")
    con = sqlite3.connect(f"file:{(ROOT / 'data' / 'database' / 'reviews.db').as_posix()}?mode=ro", uri=True)
    meta = pd.read_sql("SELECT review_id, review_body, review_rating, has_sentiment_conflict, split FROM silver_reviews", con)
    con.close()
    df = preds.merge(meta, on="review_id", how="left", validate="one_to_one")
    assert (df["split"] == "test").all(), "Tahmin dosyası yalnızca test kayıtlarını içermeli."
    df["gercek"], df["tahmin"] = df["true"].map(CLASSES), df["pred_final"].map(CLASSES)
    errors = df[df["true"] != df["pred_final"]].copy()
    errors["akis"] = errors["gercek"] + "→" + errors["tahmin"]
    sample = (errors.groupby("akis", group_keys=False)
              .apply(lambda g: g.sample(min(PER_FLOW, len(g)), random_state=SEED)).reset_index(drop=True))
    rows = []
    for _, r in sample.iterrows():
        body = str(r["review_body"])
        tags = [k for k, p in FLAGS.items() if p.search(body)]
        if r["has_sentiment_conflict"]:
            tags.append("çelişkili etiket grubu")
        rows.append({"akis": r["akis"], "yildiz": int(r["review_rating"]), "gercek": r["gercek"], "tahmin": r["tahmin"],
                     "p_Olumsuz": round(r["p_olumsuz"], 3), "p_Notr": round(r["p_notr"], 3), "p_Olumlu": round(r["p_olumlu"], 3),
                     "g10_guvenilirlik": round(r["reliability"], 3), "otomatik_isaretler": ", ".join(tags) or "—",
                     "maskeli_metin": mask(body)})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "g46_gercek_hata_ornekleri.csv", index=False, encoding="utf-8-sig")
    flow_counts = errors["akis"].value_counts()
    lines = ["# G46 — Gerçek test hatalarından maskeli örnekler (G092-T02)", "",
             f"Toplam test hatası: {len(errors):,} / {len(df):,} (hata oranı {len(errors) / len(df):.4f}). "
             f"Akış başına {PER_FLOW} örnek, tohum {SEED}. Test tahminleri yalnızca okundu; model/eşik değiştirilmedi.", "",
             "| Akış | Toplam hata |", "|---|---|"] + [f"| {k} | {v} |" for k, v in flow_counts.items()] + [
             "", "**Uyarı:** 'otomatik_isaretler' düzenli ifadeyle üretilmiştir; insan yargısı değildir. Bir örneğin "
             "'model hatası' mı yoksa 'etiket gürültüsü' mü olduğu yalnızca insan incelemesiyle belirlenebilir "
             "(docs/insan_inceleme_yonergesi.md). *G10 güvenilirlik: artifacts/evaluation/g10 tahmin dosyasındaki 'reliability' sütunu (G10 aşamasının eski izotonik güvenilirlik tahmini; 0,00 gibi değerlerin kök nedeni reports/metrics/g23_kalibrasyon.json → root_cause_zero_reliability); uygulamadaki sıcaklık-kalibreli güvenle aynı büyüklük değildir. Metinler maskeli ve kısaltılmıştır; ürün adı yazılmamıştır.", "",
             "| # | Akış | ★ | p(Olumsuz/Nötr/Olumlu) | G10 güvenilirlik* | Otomatik işaretler | Maskeli metin |", "|---|---|---|---|---|---|---|"]
    for i, r in out.iterrows():
        text = r["maskeli_metin"].replace("|", "/")
        lines.append(f"| {i + 1} | {r['akis']} | {r['yildiz']} | {r['p_Olumsuz']:.2f}/{r['p_Notr']:.2f}/{r['p_Olumlu']:.2f} | "
                     f"{r["g10_guvenilirlik"]:.2f} | {r['otomatik_isaretler']} | {text} |")
    (OUT / "g46_gercek_hata_ornekleri.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
