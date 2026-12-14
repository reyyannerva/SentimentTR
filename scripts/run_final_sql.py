"""Final rapor için beş SQL sorgusunu (sql/final/S1–S5) proje veritabanında SALT OKUNUR çalıştırır.

Her sorgu için gerçek çıktı CSV + Markdown tablosu yazılır ve sonuç, SQL kullanmadan pandas ile bağımsız olarak
yeniden hesaplanıp karşılaştırılır. Veritabanı değiştirilmez (``mode=ro`` URI).

Kullanım:  python scripts/run_final_sql.py
Çıktı:     reports/final_evidence/sql/  (S*.csv, S*.md, sql_dogrulama.json)
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "database" / "reviews.db"
SQL_DIR = ROOT / "sql" / "final"
OUT = ROOT / "reports" / "final_evidence" / "sql"
ORDER = {"Olumsuz": 1, "Nötr": 2, "Olumlu": 3}


def md_table(df: pd.DataFrame) -> str:
    """Bağımlılıksız Markdown tablosu (ondalık ayırıcı nokta; değerler CSV ile aynı)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def connect() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)


def independent(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Aynı soruların SQL'siz (pandas) yanıtları."""
    n = len(df)
    s1 = df.groupby("review_rating").size().rename("yorum_sayisi").reset_index()
    s1["oran_yuzde"] = (100 * s1["yorum_sayisi"] / n).round(2)
    s2 = df.groupby("sentiment_label").size().rename("yorum_sayisi").reset_index()
    s2["oran_yuzde"] = (100 * s2["yorum_sayisi"] / n).round(2)
    s2 = s2.sort_values("sentiment_label", key=lambda s: s.map(ORDER))
    s3 = df.groupby("sentiment_label")["char_len"].agg(["size", "mean", "min", "max"]).reset_index()
    s3 = s3.sort_values("sentiment_label", key=lambda s: s.map(ORDER))
    g = df.groupby("product_name")
    s4 = pd.DataFrame({"yorum_sayisi": g.size(), "ort_yildiz": g["review_rating"].mean()})
    s4 = s4[s4["yorum_sayisi"] >= 200].reset_index().sort_values(["ort_yildiz", "yorum_sayisi"], ascending=[True, False]).head(10)
    bins = pd.cut(df["char_len"], [-1, 19, 49, 99, 199, np.inf], labels=["1", "2", "3", "4", "5"])
    s5 = df.groupby(bins, observed=True)["review_rating"].agg(["size", "mean"]).reset_index()
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"database": DB.relative_to(ROOT).as_posix(), "opened_read_only": True,
                    "executed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "queries": {}}
    with connect() as con:
        base = pd.read_sql_query("SELECT review_rating, sentiment_label, char_len, product_name FROM gold_model_ready", con)
        ind = independent(base)
        results = {}
        for path in sorted(SQL_DIR.glob("S*.sql")):
            qid = path.stem.split("_")[0]
            t0 = time.perf_counter()
            res = pd.read_sql_query(path.read_text(encoding="utf-8"), con)
            ms = (time.perf_counter() - t0) * 1000
            results[qid] = res
            res.to_csv(OUT / f"{path.stem}.csv", index=False, encoding="utf-8")
            (OUT / f"{path.stem}.md").write_text(
                f"# {path.stem}\n\n```sql\n{path.read_text(encoding='utf-8').strip()}\n```\n\n**Gerçek çıktı** "
                f"({len(res)} satır, {ms:.0f} ms):\n\n{md_table(res)}\n", encoding="utf-8")
            report["queries"][qid] = {"file": path.relative_to(ROOT).as_posix(), "rows": len(res), "ms": round(ms, 1)}
    checks = {
        "S1": np.array_equal(results["S1"]["yorum_sayisi"], ind["S1"]["yorum_sayisi"])
              and np.allclose(results["S1"]["oran_yuzde"], ind["S1"]["oran_yuzde"]),
        "S2": list(results["S2"]["yorum_sayisi"]) == list(ind["S2"]["yorum_sayisi"])
              and np.allclose(results["S2"]["oran_yuzde"], ind["S2"]["oran_yuzde"]),
        "S3": np.allclose(results["S3"]["ort_karakter"], ind["S3"]["mean"].round(2))
              and list(results["S3"]["en_uzun"]) == list(ind["S3"]["max"]),
        "S4": list(results["S4"]["yorum_sayisi"]) == list(ind["S4"]["yorum_sayisi"])
              and np.allclose(results["S4"]["ort_yildiz"], ind["S4"]["ort_yildiz"].round(3)),
        "S5": list(results["S5"]["yorum_sayisi"]) == list(ind["S5"]["size"])
              and np.allclose(results["S5"]["ort_yildiz"], ind["S5"]["mean"].round(3)),
    }
    report["independent_pandas_check"] = {k: bool(v) for k, v in checks.items()}
    report["total_gold_records"] = int(len(base))
    report["sum_check_S1_equals_total"] = int(results["S1"]["yorum_sayisi"].sum()) == len(base)
    report["products_with_at_least_200_reviews"] = int((base.groupby("product_name").size() >= 200).sum())
    (OUT / "sql_dogrulama.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for qid, res in results.items():
        print(f"\n== {qid} ==\n{res.to_string(index=False)}")
    print("\nBağımsız pandas denetimi:", report["independent_pandas_check"])
    return 0 if all(checks.values()) and report["sum_check_S1_equals_total"] else 1


if __name__ == "__main__":
    sys.exit(main())
