"""G28 — Uygulama servis katmanının uçtan uca performans ölçümü (girdi kapısı + kalibrasyon + model, yerel CPU).

Kullanım:  python scripts/measure_performance.py [--note "eşzamanlı yük açıklaması"]
Kayıt: reports/metrics/g28_performans.json (metin içermez). Ölçüm metinleri sentetiktir (examples/davranis_v2.tsv).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "reports" / "metrics" / "g28_performans.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    from sentimenttr import storage_boot

    storage_boot.apply()
    process = psutil.Process(os.getpid())
    rss_start = process.memory_info().rss / 2**20
    from sentimenttr.app import services

    started = time.perf_counter()
    diagnostics = services.load_active_model()
    load_seconds = time.perf_counter() - started
    active = diagnostics.active
    rss_loaded = process.memory_info().rss / 2**20
    with (ROOT / "examples" / "davranis_v2.tsv").open(encoding="utf-8") as handle:
        texts = [r["metin"] for r in csv.DictReader(handle, delimiter="\t")]
    services.predict(active, texts[:4])  # ısınma
    single = []
    for _ in range(3):
        for text in texts:
            t0 = time.perf_counter()
            services.predict(active, [text])
            single.append((time.perf_counter() - t0) * 1000)
    batch = (texts * 14)[:640]
    t0 = time.perf_counter()
    for start in range(0, len(batch), services.BATCH_CHUNK):
        services.predict(active, batch[start:start + services.BATCH_CHUNK])
    batch_seconds = time.perf_counter() - t0
    explain_ms = []
    for text in texts[:10]:
        t0 = time.perf_counter()
        services.explain(active, text)
        explain_ms.append((time.perf_counter() - t0) * 1000)
    single.sort()
    rss_before_star = process.memory_info().rss / 2**20
    star_record = None
    star, reason = services.load_star_model() if services.star_model_status()["available"] else (None, "ağırlık yok")
    if star is not None:
        t0 = time.perf_counter()
        star.predict(texts[:2])
        star_ms = []
        for text in texts:
            t1 = time.perf_counter()
            star.predict([text])
            star_ms.append((time.perf_counter() - t1) * 1000)
        star_record = {"model_id": star.manifest["model_id"], "single_prediction_ms_median": round(statistics.median(star_ms), 1),
                       "additional_rss_mb": round(process.memory_info().rss / 2**20 - rss_before_star, 1)}
    else:
        star_record = {"unavailable": reason}
    record = {
        "stage": "G28 performans", "run": time.strftime("%Y-%m-%dT%H:%M:%S"), "model_id": active.model_id,
        "calibration": bool(active.calibration), "threads": 8, "cpu": "Intel i9-13900H (20 iş parçacığı)",
        "concurrent_load_note": args.note,
        "load_seconds": round(load_seconds, 2),
        "rss_mb": {"before_load": round(rss_start, 1), "after_load": round(rss_loaded, 1),
                   "after_measurement": round(process.memory_info().rss / 2**20, 1)},
        "single_prediction_ms": {"n": len(single), "median": round(statistics.median(single), 1),
                                 "p95": round(single[int(0.95 * len(single)) - 1], 1), "max": round(single[-1], 1)},
        "batch": {"texts": len(batch), "chunk": services.BATCH_CHUNK, "seconds": round(batch_seconds, 2),
                  "texts_per_second": round(len(batch) / batch_seconds, 1)},
        "explanation_ms_median": round(statistics.median(explain_ms), 1),
        "experimental_star_model": star_record,
        "protocol_budget": {"cpu_ms_single": 60, "ram_gb": 1.5},
    }
    RECORD.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
