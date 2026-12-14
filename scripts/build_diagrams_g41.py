"""G41 — Mimari diyagramları (PNG + SVG): ETL akışı, Bronze–Silver–Gold, veritabanı şeması, ham veriden çıkarıma akış.

Sayılar kayıtlı artefaktlardan / salt-okunur veritabanından okunur. Kullanım:  python scripts/build_diagrams_g41.py
Çıktı: reports/final_evidence/etl/diyagramlar/*.png|svg
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_evidence" / "etl" / "diyagramlar"
INK, MUTED, LINE = "#1f2933", "#52606d", "#9aa5b1"
FILL = {"src": "#eef2f7", "bronze": "#f6e7d8", "silver": "#eceff3", "gold": "#fbf1cf", "app": "#e6f2ec", "proc": "#ffffff"}


def box(ax, x, y, w, h, title, body="", kind="proc", size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FILL[kind], ec=LINE, lw=1.2))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=size, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=size - 2, color=MUTED, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, label=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", va="bottom", fontsize=8, color=MUTED)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("kaydedildi:", name)


def counts():
    con = sqlite3.connect(f"file:{(ROOT / 'data' / 'database' / 'reviews.db').as_posix()}?mode=ro", uri=True)
    c = {"bronze": con.execute("SELECT COUNT(*) FROM bronze_reviews").fetchone()[0],
         "silver": con.execute("SELECT COUNT(*) FROM silver_reviews").fetchone()[0],
         "groups": con.execute("SELECT COUNT(DISTINCT text_group_id) FROM silver_reviews").fetchone()[0],
         "products": con.execute("SELECT COUNT(DISTINCT product_name) FROM silver_reviews").fetchone()[0]}
    c.update(dict(con.execute("SELECT split, COUNT(*) FROM silver_reviews GROUP BY split").fetchall()))
    con.close()
    return c


def fmt(n):
    return f"{n:,}".replace(",", ".")


def etl_flow(c):
    fig, ax = canvas(15, 3.2)
    steps = [("Kaggle CSV", f"trendyol.csv\n{fmt(c['bronze'])} satır\nSHA-256 doğrulandı (G02)", "src"),
             ("G04 Ön işleme", "Unicode NFC, Türkçe I/İ\nduyarlı küçük harf\ne-posta/URL/telefon maskesi\n3.876 yinelenen çıkarıldı", "proc"),
             ("G05 ETL", "atomik SQLite yazımı\nCHECK + yabancı anahtar\nbütünlük denetimi", "proc"),
             ("G06 Bölme", "StratifiedGroupKFold\n(text_group_id, tohum 42)\n70/15/15", "proc"),
             ("reviews.db", "Bronze / Silver / Gold\n+ analiz görünümleri\nPRAGMA user_version 2", "gold")]
    for i, (t, b, k) in enumerate(steps):
        box(ax, 0.3 + i * 2.95, 0.9, 2.5, 1.9, t, b, k)
        if i:
            arrow(ax, 0.3 + i * 2.95 - 0.45, 1.85, 0.3 + i * 2.95 - 0.02, 1.85)
    ax.text(7.5, 0.4, "Ham dosya hiçbir aşamada değiştirilmez; her aşama girdi SHA-256'sını önce/sonra doğrular. "
            "Yeniden üretim: python scripts/etl_reproduction_g41.py", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "01_etl_akisi")


def medallion(c):
    fig, ax = canvas(14, 4.0)
    box(ax, 0.3, 1.0, 3.6, 2.7, "Bronze", f"bronze_reviews\n{fmt(c['bronze'])} kayıt\n\nham satır, değiştirilmez\nsource_row_id (PK)\n"
        "product_name, review_body,\nreview_rating", "bronze")
    box(ax, 5.2, 1.0, 3.6, 2.7, "Silver", f"silver_reviews\n{fmt(c['silver'])} kayıt\n\n− 3.876 birebir yinelenen\n"
        f"clean_text, sentiment_label\n{fmt(c['groups'])} metin grubu\nçelişki bayrakları, split", "silver")
    box(ax, 10.1, 1.0, 3.6, 2.7, "Gold (görünümler)", "gold_model_ready\ngold_text_model_input\n\nmodel girdisi: clean_text\n"
        "hedef: sentiment_label\nbölme: split (train/val/test)", "gold")
    arrow(ax, 3.95, 2.35, 5.15, 2.35, "tekilleştirme")
    arrow(ax, 8.85, 2.35, 10.05, 2.35, "görünüm")
    ax.text(7.0, 0.45, f"Muhasebe: {fmt(c['bronze'])} − 3.876 = {fmt(c['silver'])}; açıklanmamış kayıp 0 "
            f"(analysis_bronze_silver_accounting). Bölmeler: train {fmt(c.get('train', 0))} · validation "
            f"{fmt(c.get('validation', 0))} · test {fmt(c.get('test', 0))}", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "02_bronze_silver_gold")


def schema():
    fig, ax = canvas(15, 5.3)
    con = sqlite3.connect(f"file:{(ROOT / 'data' / 'database' / 'reviews.db').as_posix()}?mode=ro", uri=True)

    def cols(t):
        return "\n".join(f"{'PK ' if r[5] else ''}{r[1]} : {r[2]}" for r in con.execute(f"PRAGMA table_info({t})"))

    box(ax, 0.3, 2.7, 3.8, 2.2, "bronze_reviews", cols("bronze_reviews"), "bronze", 10)
    box(ax, 5.2, 0.4, 4.6, 4.5, "silver_reviews", cols("silver_reviews") + "\n\nFK source_row_id → bronze_reviews", "silver", 10)
    box(ax, 0.3, 0.4, 3.8, 2.0, "etl_metadata", cols("etl_metadata") + "\n(kaynak SHA-256, sayımlar,\nG06 parmak izi)", "src", 10)
    views = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='view' ORDER BY name")]
    con.close()
    box(ax, 10.9, 0.4, 3.8, 4.5, "Görünümler (VIEW)", "\n".join(views), "gold", 10)
    arrow(ax, 5.15, 3.8, 4.15, 3.8, "FK")
    arrow(ax, 9.85, 2.6, 10.85, 2.6, "SELECT")
    save(fig, "03_veritabani_semasi")


def inference_flow():
    fig, ax = canvas(16, 3.6)
    steps = [("Girdi", "tek yorum (≤ 5.000 karakter)\nveya CSV (≤ 5 MB, ≤ 2.000 satır)", "src"),
             ("Girdi kalitesi kapısı", "boş / yalnız rakam-sembol /\nsözlük dışı → tahmin YOK\nemoji, çok kısa → uyarı", "proc"),
             ("Ön işleme", "eğitimle aynı fonksiyon\n(features.prepare_inference_texts)\n@kullanıcı maskeleme", "proc"),
             ("G092-T02 BERTurk", "3 sınıf logit\nsıcaklık ölçekleme\n(kalibrasyon)", "gold"),
             ("Çıktı", "etiket + olasılıklar\ngüven düzeyi (uyarıda ≤ Düşük)\nkelime duyarlılığı (occlusion)\n"
              "isteğe bağlı: deneysel 1–5★", "app")]
    for i, (t, b, k) in enumerate(steps):
        box(ax, 0.3 + i * 3.15, 0.9, 2.75, 2.3, t, b, k, 9.5)
        if i:
            arrow(ax, 0.3 + i * 3.15 - 0.4, 2.05, 0.3 + i * 3.15 - 0.02, 2.05)
    ax.text(8.0, 0.4, "Tüm işlem yerel CPU'da, çevrimdışı; yüklenen dosyalar diske yazılmaz. CSV dışa aktarımında formül "
            "enjeksiyonu nötrleştirilir.", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "04_hamdan_cikarima_akis")


def main() -> int:
    c = counts()
    etl_flow(c)
    medallion(c)
    schema()
    inference_flow()
    return 0


if __name__ == "__main__":
    sys.exit(main())
