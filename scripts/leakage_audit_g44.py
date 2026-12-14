"""G44 — Bağımsız sızıntı denetimi (salt-okunur DB + kayıtlı artefaktlar). Yeni eğitim/ayar yoktur.

Kullanım:  python scripts/leakage_audit_g44.py
Çıktı:     reports/final_evidence/degerlendirme/g44_sizinti_denetimi.json
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_evidence" / "degerlendirme" / "g44_sizinti_denetimi.json"


def main() -> int:
    con = sqlite3.connect(f"file:{(ROOT / 'data' / 'database' / 'reviews.db').as_posix()}?mode=ro", uri=True)
    df = pd.read_sql("SELECT review_id, source_row_id, clean_text, text_group_id, product_name, split, sentiment_label "
                     "FROM silver_reviews", con)
    con.close()
    parts = {s: df[df.split == s] for s in ("train", "validation", "test")}
    checks = {}
    for col in ("review_id", "source_row_id", "text_group_id", "clean_text"):
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            checks[f"{col}: {a}∩{b} = 0"] = len(set(parts[a][col]) & set(parts[b][col])) == 0
    # Boşluk/noktalama normalize edilmiş yakın-kopya (basit anahtar) kesişimi — bilgi amaçlı
    key = df.clean_text.str.replace(r"[^\w]+", "", regex=True)
    df = df.assign(_k=key)
    near = len(set(df[df.split == "train"]._k) & set(df[df.split == "test"]._k))
    prod_overlap = len(set(parts["train"].product_name) & set(parts["test"].product_name))
    pred = pd.read_parquet(ROOT / "artifacts" / "evaluation" / "g10" / "test_predictions.parquet")
    checks["G10 test tahminleri yalnızca test kayıtları"] = set(pred.review_id) == set(parts["test"].review_id)
    calib = json.loads((ROOT / "reports" / "metrics" / "g23_kalibrasyon.json").read_text(encoding="utf-8"))
    flat = json.dumps(calib, ensure_ascii=False).lower()
    result = {
        "kontroller": checks, "hepsi_gecti": all(checks.values()),
        "bilgi": {
            "noktalama/boşluk-normalize anahtar train∩test (yakın kopya vekili)": near,
            "train∩test ortak ürün sayısı": prod_overlap,
            "ürün sayısı (toplam)": int(df.product_name.nunique()),
            "kalibrasyon raporunda 'test' kullanımı ifadesi": [k for k in ("test_partition_accessed", "test") if k in flat][:1],
        },
        "yorum": ("Bölme grup anahtarı text_group_id'dir (aynı temiz metin aynı bölümde). Ürün düzeyinde ayrım YAPILMAMIŞTIR: "
                  "aynı ürünün yorumları farklı bölümlerde olabilir; bu, ürün-genellemesi iddiasını sınırlar (yeni ürünlere "
                  "genelleme ölçülmedi). Noktalama/boşluk farkıyla ayrışan yakın kopyalar farklı gruplara düşebilir; sayısı "
                  "'bilgi' altında raporlanır ve bir sınırlılıktır."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["hepsi_gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
