"""G19 — İnsan incelemesi (K1): kör etiketleme kuyruğu, etiket kaydı ve inceleme sonrası analiz.

İlkeler:
* İnsan etiketleri özgün veri seti etiketlerinden **ayrı** dosyalarda tutulur; SQLite ve G11 formu değiştirilmez.
* 1. aşamada (kör etiketleme) yıldız, yıldız etiketi, model tahmini, güven ve otomatik kategori gösterilmez.
* Etiketler modele otomatik olarak eklenmez; yeniden eğitim ayrı, onaylı bir protokol gerektirir.
* Örneklem G11'de **model hatalarından** tabakalı seçilmiştir. Oranlar veri setinin geneline genellenemez.
* Kuyruk ve etiket dosyaları ham metin içerdiği için Git dışında, ``artifacts/evaluation/g19`` altında tutulur.
  Depoya yalnızca metin içermeyen toplu özet (``reports/metrics/g19_insan_inceleme.json``) yazılır.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config

CLASS_ORDER = ["Olumsuz", "Nötr", "Olumlu"]
HUMAN_LABELS = ["Olumsuz", "Nötr", "Olumlu", "Belirsiz"]
SOURCE_FORM = config.ARTIFACTS_DIR / "evaluation" / "g11" / "insan_inceleme_formu.csv"
REVIEW_DIR = config.ARTIFACTS_DIR / "evaluation" / "g19"
QUEUE_PATH = REVIEW_DIR / "inceleme_kuyrugu.csv"
SUMMARY_JSON = config.METRICS_DIR / "g19_insan_inceleme.json"
HIDDEN_COLUMNS = ["yildiz", "yildiz_etiketi", "model_tahmini", "guvenilirlik", "otomatik_kategori"]
ANNOTATION_COLUMNS = ["kayit_no", "review_id", "insan_etiketi", "karisik_duygu", "not", "inceleyen",
                      "kaydedilme_zamani", "duzeltme_sayisi"]


class ReviewError(ValueError):
    """Geçersiz inceleme girdisi."""


def annotation_path(annotator: str) -> Path:
    safe = "".join(ch for ch in annotator.strip().lower() if ch.isalnum() or ch in "_-")[:32]
    if not safe:
        raise ReviewError("İnceleyen adı boş olamaz (yalnızca harf, rakam, _ ve -).")
    return REVIEW_DIR / f"insan_etiketleri_{safe}.csv"


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


# --------------------------------------------------------------------------- kuyruk


def build_queue(form_path: Path = SOURCE_FORM, out_path: Path = QUEUE_PATH, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """G11 formunu `review_id` ile eşler, metni maskeler, sunum sırasını karıştırır (kategori sırası yanlılığına karşı)."""
    from sentimenttr.transformer_integration import mask_mentions

    form = pd.read_csv(form_path)
    predictions = pd.read_parquet(config.ARTIFACTS_DIR / "evaluation" / "g10" / "test_predictions.parquet")
    connection = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    test = pd.read_sql_query("SELECT review_id, clean_text, review_rating FROM silver_reviews WHERE split = 'test'", connection)
    joined = test.merge(predictions, on="review_id")
    joined["model_tahmini"] = [CLASS_ORDER[i] for i in joined["pred_final"]]
    candidates = form.merge(joined, left_on=["metin", "yildiz", "model_tahmini"],
                            right_on=["clean_text", "review_rating", "model_tahmini"], how="left")
    candidates = candidates[(candidates["reliability"] - candidates["guvenilirlik"]).abs() <= 6e-4]
    counts = candidates.groupby("kayit_no")["review_id"].nunique()
    if set(counts.index) != set(form["kayit_no"]):
        raise ReviewError("Formdaki bazı kayıtlar test tahminleriyle eşlenemedi.")
    chosen = candidates.sort_values("review_id").groupby("kayit_no").head(1).set_index("kayit_no")
    queue = form.set_index("kayit_no").loc[:, ["metin", *HIDDEN_COLUMNS]].copy()
    queue["review_id"] = chosen["review_id"]
    queue["eslesen_ozdes_kayit"] = counts
    queue["metin"] = [mask_mentions(t) for t in queue["metin"]]
    queue = queue.reset_index()
    order = np.random.default_rng(seed).permutation(len(queue))
    queue = queue.iloc[order].reset_index(drop=True)
    queue.insert(0, "sira", range(1, len(queue) + 1))
    _atomic_write_csv(queue, out_path)
    return queue


def load_queue(path: Path = QUEUE_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError("İnceleme kuyruğu yok: `python -m sentimenttr.human_review --build-queue` çalıştırın.")
    return pd.read_csv(path, keep_default_na=False)


def blind_view(queue: pd.DataFrame) -> pd.DataFrame:
    """1. aşama görünümü: gizli sütunlar çıkarılır."""
    return queue.drop(columns=[c for c in HIDDEN_COLUMNS if c in queue.columns])


# --------------------------------------------------------------------------- etiketler


def load_annotations(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=ANNOTATION_COLUMNS)
    frame = pd.read_csv(path, keep_default_na=False)
    validate_annotations(frame)
    return frame


def validate_annotations(frame: pd.DataFrame, queue: pd.DataFrame | None = None) -> None:
    missing = set(ANNOTATION_COLUMNS) - set(frame.columns)
    if missing:
        raise ReviewError(f"Eksik sütunlar: {sorted(missing)}")
    if frame["kayit_no"].duplicated().any():
        raise ReviewError("Aynı kayıt birden fazla kez etiketlenmiş.")
    bad = set(frame["insan_etiketi"]) - set(HUMAN_LABELS)
    if bad:
        raise ReviewError(f"Geçersiz etiket: {sorted(bad)}")
    if queue is not None:
        expected = dict(zip(queue["kayit_no"], queue["review_id"]))
        for no, rid in zip(frame["kayit_no"], frame["review_id"]):
            if expected.get(int(no)) != rid:
                raise ReviewError(f"Kayıt {no} için review_id kuyrukla uyuşmuyor.")


def save_annotation(path: Path, queue: pd.DataFrame, kayit_no: int, label: str, mixed: bool, note: str,
                    annotator: str) -> pd.DataFrame:
    """Tek bir etiketi kaydeder veya düzeltir (kayıt başına tek satır; düzeltme sayısı artar). Atomik yazar."""
    if label not in HUMAN_LABELS:
        raise ReviewError("Bir etiket seçin: Olumsuz, Nötr, Olumlu veya Belirsiz.")
    row = queue.loc[queue["kayit_no"] == int(kayit_no)]
    if row.empty:
        raise ReviewError("Kayıt kuyrukta yok.")
    frame = load_annotations(path)
    previous = frame.loc[frame["kayit_no"].astype(int) == int(kayit_no)]
    record = {
        "kayit_no": int(kayit_no), "review_id": row["review_id"].iloc[0], "insan_etiketi": label,
        "karisik_duygu": int(bool(mixed)), "not": str(note or "").replace("\n", " ").strip()[:500],
        "inceleyen": annotator, "kaydedilme_zamani": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duzeltme_sayisi": int(previous["duzeltme_sayisi"].iloc[0]) + 1 if not previous.empty else 0,
    }
    frame = frame.loc[frame["kayit_no"].astype(int) != int(kayit_no)]
    frame = pd.concat([frame, pd.DataFrame([record])], ignore_index=True).sort_values("kayit_no")
    validate_annotations(frame, queue)
    _atomic_write_csv(frame[ANNOTATION_COLUMNS], path)
    return frame


# --------------------------------------------------------------------------- analiz


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    from sklearn.metrics import cohen_kappa_score

    if len(set(a) | set(b)) < 2:
        return None
    return float(cohen_kappa_score(a, b))


def analyze(queue: pd.DataFrame, annotations: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """İnceleme sonrası toplu analiz (metin içermez). ``annotations``: inceleyen → etiket tablosu."""
    if not annotations:
        raise ReviewError("Henüz etiket yok.")
    primary_name = sorted(annotations)[0]
    primary = annotations[primary_name].merge(queue, on=["kayit_no", "review_id"], how="inner")
    n_total = len(queue)
    done = primary[primary["insan_etiketi"].isin(HUMAN_LABELS)]
    decided = done[done["insan_etiketi"] != "Belirsiz"]

    def crosstab(column: str) -> dict[str, dict[str, int]]:
        table = pd.crosstab(done["insan_etiketi"], done[column]).reindex(index=HUMAN_LABELS, columns=CLASS_ORDER, fill_value=0)
        return {h: {c: int(table.loc[h, c]) for c in CLASS_ORDER} for h in HUMAN_LABELS}

    outcome = np.select(
        [done["insan_etiketi"].eq("Belirsiz"),
         done["insan_etiketi"].eq(done["yildiz_etiketi"]) & done["insan_etiketi"].ne(done["model_tahmini"]),
         done["insan_etiketi"].eq(done["model_tahmini"]) & done["insan_etiketi"].ne(done["yildiz_etiketi"]),
         done["insan_etiketi"].eq(done["model_tahmini"]) & done["insan_etiketi"].eq(done["yildiz_etiketi"])],
        ["Belirsiz", "Yıldız etiketi doğru, model hatalı", "Model doğru, yıldız etiketi şüpheli", "Üçü uyumlu"],
        default="İnsan ne yıldızla ne modelle uyumlu")
    done = done.assign(sonuc=outcome)
    by_category = {
        cat: {k: int(v) for k, v in part["sonuc"].value_counts().items()}
        for cat, part in done.groupby("otomatik_kategori")
    }
    report = {
        "stage": "G19 / K1 — insan incelemesi (yıldız–metin uyumsuzluğu)",
        "annotator_primary": primary_name,
        "annotators": sorted(annotations),
        "queue_size": n_total,
        "annotated": int(len(done)),
        "complete": bool(len(done) == n_total),
        "label_counts": {k: int(v) for k, v in done["insan_etiketi"].value_counts().items()},
        "mixed_sentiment_flagged": int(done["karisik_duygu"].astype(int).sum()),
        "human_vs_star_label": {
            "agreement_excluding_ambiguous": round(float((decided["insan_etiketi"] == decided["yildiz_etiketi"]).mean()), 4) if len(decided) else None,
            "cohen_kappa_excluding_ambiguous": cohen_kappa(decided["insan_etiketi"].tolist(), decided["yildiz_etiketi"].tolist()),
            "crosstab_rows_human_cols_star": crosstab("yildiz_etiketi"),
        },
        "human_vs_model": {
            "agreement_excluding_ambiguous": round(float((decided["insan_etiketi"] == decided["model_tahmini"]).mean()), 4) if len(decided) else None,
            "cohen_kappa_excluding_ambiguous": cohen_kappa(decided["insan_etiketi"].tolist(), decided["model_tahmini"].tolist()),
            "crosstab_rows_human_cols_model": crosstab("model_tahmini"),
        },
        "outcome_counts": {k: int(v) for k, v in done["sonuc"].value_counts().items()},
        "outcome_by_automatic_category": by_category,
        "limitations": [
            "Örneklem G11'de test hatalarından kategori başına 15 kayıtla tabakalı seçildi; oranlar veri setinin "
            "geneline veya tüm hatalara genellenemez.",
            "Tek inceleyen varsa etiketler bir kişinin yargısıdır; inceleyenler arası uyum ölçülmemiştir.",
            "Metinler ön işlenmiş (küçük harf, maskeli) hâliyle gösterilmiştir.",
            "Ayırt edilemeyen özdeş kayıtlarda (aynı metin, yıldız ve tahmin) tek temsilci etiketlenmiştir.",
        ],
    }
    if len(annotations) >= 2:
        names = sorted(annotations)
        a, b = annotations[names[0]], annotations[names[1]]
        both = a.merge(b, on="kayit_no", suffixes=("_1", "_2"))
        report["inter_annotator"] = {
            "pair": names[:2], "n": int(len(both)),
            "agreement": round(float((both["insan_etiketi_1"] == both["insan_etiketi_2"]).mean()), 4) if len(both) else None,
            "cohen_kappa": cohen_kappa(both["insan_etiketi_1"].tolist(), both["insan_etiketi_2"].tolist()),
        }
    return report


def all_annotations() -> dict[str, pd.DataFrame]:
    out = {}
    for path in sorted(REVIEW_DIR.glob("insan_etiketleri_*.csv")):
        frame = load_annotations(path)
        if len(frame):
            out[path.stem.removeprefix("insan_etiketleri_")] = frame
    return out


def write_summary() -> dict[str, Any]:
    report = analyze(load_queue(), all_annotations())
    report["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    SUMMARY_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="SentimentTR insan incelemesi (K1)")
    parser.add_argument("--build-queue", action="store_true", help="G11 formundan kör inceleme kuyruğunu oluşturur.")
    parser.add_argument("--summary", action="store_true", help="Etiketlerden toplu analizi yazar.")
    args = parser.parse_args(argv)
    if args.build_queue:
        queue = build_queue()
        print(f"Kuyruk oluşturuldu: {QUEUE_PATH} ({len(queue)} kayıt; "
              f"{int((queue['eslesen_ozdes_kayit'] > 1).sum())} kayıt birden çok özdeş test kaydına karşılık gelir)")
    if args.summary:
        report = write_summary()
        print(json.dumps({k: report[k] for k in ("annotated", "complete", "label_counts")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
