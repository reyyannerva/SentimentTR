"""G64 — veri odaklı insan doğrulama protokolü (mantık katmanı; arayüz: ``app/annotation_main.py``).

Kuyruklar (``scripts/g63_etiket_kalitesi.py`` üretir; yalnız fit kayıtları, test/validation YOK):

- **A_temsili** — yıldız-tabakalı rastgele 150 kayıt. Etiketleyiciler arası uyum ve yıldız etiketi ↔ insan duygusu
  uyumu bu kuyrukta tahmin edilir. Yıldız tabakalaması nedeniyle oranlar, doğal dağılıma ağırlıklandırılarak
  (``weighted_agreement``) genellenir.
- **B_hedefli** — Confident Learning ile işaretlenmiş 300 kayıt. Yalnız iyileştirme fırsatlarını bulmak içindir;
  **genel hata yaygınlığını tahmin etmek için KULLANILMAZ** (seçim yanlıdır).

Kör protokol: etiketleyici önce yalnız ürün adını ve yorum metnini görür. ``_gizli_`` ile başlayan sütunlar
(özgün yıldız, özgün etiket, model tahmini, önerilen kategori) yalnız kuyruğun tamamı etiketlendikten sonra gösterilir.

Hiçbir insan etiketi modele veya özgün veriye otomatik eklenmez. Sentetik/benzetilmiş etiket üretilmez.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sentimenttr import config

QUEUE_DIR = config.PROJECT_ROOT / "reports" / "manual_review"
SENTIMENT = ("Olumsuz", "Nötr", "Olumlu", "Karar verilemiyor")
SATISFACTION = ("1 — çok memnuniyetsiz", "2", "3", "4", "5 — çok memnun", "Karar verilemiyor")
FIELDS = ["kuyruk", "review_id", "etiketleyen", "dilsel_duygu", "algilanan_memnuniyet", "karisik_duygu", "belirsiz",
          "yetersiz_bilgi", "ironi", "guven", "gerekce", "zaman"]
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

# Çaba tahmini: kayıt başına ~25 sn (kısa metin, 8 alan) + oturum başına 10 dk yönerge/ısınma
SEC_PER_RECORD = 25


class AnnotationError(ValueError):
    pass


def queue_path(name: str) -> Path:
    return QUEUE_DIR / f"g64_kuyruk_{name}.csv"


def load_queue(name: str) -> pd.DataFrame:
    q = pd.read_csv(queue_path(name), keep_default_na=False)
    if q["review_id"].duplicated().any():
        raise AnnotationError("Kuyrukta yinelenen review_id var.")
    return q


def blind(q: pd.DataFrame) -> pd.DataFrame:
    """Etiketleyiciye gösterilecek sütunlar: gizli sütunlar KESİNLİKLE çıkarılır."""
    return q[[c for c in q.columns if not c.startswith("_gizli_")]].copy()


def annotation_path(annotator: str, queue: str) -> Path:
    if not _NAME.match(annotator or ""):
        raise AnnotationError("Etiketleyen adı yalnız harf, rakam, _ ve - içerebilir (en çok 32).")
    return QUEUE_DIR / f"g64_etiketler_{queue}_{annotator}.csv"


def load_annotations(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path, keep_default_na=False, dtype={"review_id": str})


def save_annotation(path: Path, queue: pd.DataFrame, record: dict) -> pd.DataFrame:
    """Bir etiketi ekler/günceller (aynı review_id için son kayıt geçerlidir). Atomik yazım."""
    if str(record["review_id"]) not in set(queue["review_id"].astype(str)):
        raise AnnotationError("Kayıt bu kuyrukta değil.")
    if record["dilsel_duygu"] not in SENTIMENT:
        raise AnnotationError("Geçersiz dilsel duygu etiketi.")
    if record["algilanan_memnuniyet"] not in SATISFACTION:
        raise AnnotationError("Geçersiz memnuniyet değeri.")
    if not 1 <= int(record["guven"]) <= 5:
        raise AnnotationError("Güven 1–5 olmalı.")
    rec = {**{k: "" for k in FIELDS}, **record, "zaman": datetime.now().isoformat(timespec="seconds")}
    for k in ("karisik_duygu", "belirsiz", "yetersiz_bilgi", "ironi"):
        rec[k] = int(bool(rec[k]))
    df = load_annotations(path)
    df = df[df["review_id"].astype(str) != str(rec["review_id"])]
    df = pd.concat([df, pd.DataFrame([rec])[FIELDS]], ignore_index=True)
    tmp = Path(path).with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)
    return df


def reveal_allowed(queue: pd.DataFrame, ann: pd.DataFrame) -> bool:
    return set(queue["review_id"].astype(str)) <= set(ann["review_id"].astype(str))


def cohen_kappa(a: list, b: list) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    if len(a) == 0:
        return float("nan")
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agreement(ann1: pd.DataFrame, ann2: pd.DataFrame, field: str = "dilsel_duygu") -> dict:
    m = ann1.merge(ann2, on="review_id", suffixes=("_1", "_2"))
    a, b = m[f"{field}_1"].tolist(), m[f"{field}_2"].tolist()
    return {"ortak_kayıt": len(m), "yüzde_uyum": round(float(np.mean(np.array(a) == np.array(b))), 4) if len(m) else None,
            "cohen_kappa": round(cohen_kappa(a, b), 4) if len(m) else None}


def star_vs_human(queue: pd.DataFrame, ann: pd.DataFrame, star_share: dict[int, float] | None = None) -> dict:
    """Yıldız etiketi ↔ insan dilsel duygusu uyumu; kuyruk A için doğal yıldız dağılımına ağırlıklandırılmış."""
    m = queue.merge(ann, on="review_id")
    m = m[m["dilsel_duygu"] != "Karar verilemiyor"]
    if m.empty:
        return {"n": 0}
    m["uyum"] = m["_gizli_ozgun_etiket"] == m["dilsel_duygu"]
    per_star = m.groupby("_gizli_ozgun_yildiz")["uyum"].agg(["mean", "size"])
    out = {"n": int(len(m)), "ham_uyum": round(float(m["uyum"].mean()), 4),
           "yıldız_başına": {int(k): {"uyum": round(float(v["mean"]), 4), "n": int(v["size"])} for k, v in per_star.iterrows()}}
    if star_share:
        w = sum(star_share.get(int(k), 0) * v["mean"] for k, v in per_star.iterrows())
        out["doğal_dağılıma_ağırlıklı_uyum"] = round(float(w / sum(star_share.get(int(k), 0) for k in per_star.index)), 4)
    return out


def effort_table(sizes=(60, 150, 300, 500)) -> pd.DataFrame:
    """Yaklaşık çaba ve istatistiksel değer (%95 GA yarı genişliği, p = 0,5 en kötü durum)."""
    rows = []
    for n in sizes:
        rows.append({"kayıt": n, "tahmini_süre_dk": round(n * SEC_PER_RECORD / 60 + 10),
                     "oran_GA95_yarı_genişlik": round(1.96 * np.sqrt(0.25 / n), 3),
                     "3★_başına_kayıt(A, 5 tabaka)": n // 5})
    return pd.DataFrame(rows)
