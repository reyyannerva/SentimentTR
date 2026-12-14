"""G41 — ETL (G05) + bölme ataması (G06)'nin denetimli yeniden üretimi (üretim veritabanına DOKUNMAZ).

Gerekli girdiler .tmp/etl_repro/ altında geçici bir proje köküne kopyalanır, ``etl.run_etl(project_root=...)`` orada
çalıştırılır ve üretilen SQLite, üretim veritabanıyla (salt-okunur açılır) karşılaştırılır: şema nesneleri, tablo/görünüm
satır sayıları ve tablo içeriklerinin sıra bağımsız özetleri. Üretim DB'sinin SHA-256 değeri önce/sonra doğrulanır.

Kullanım:  python scripts/etl_reproduction_g41.py
Çıktı:     reports/final_evidence/etl/g41_etl_yeniden_uretim.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TMP_ROOT = ROOT / ".tmp" / "etl_repro"
PROD_DB = ROOT / "data" / "database" / "reviews.db"
OUT = ROOT / "reports" / "final_evidence" / "etl" / "g41_etl_yeniden_uretim.json"
INPUTS = ["data/raw/trendyol.csv", "data/processed/reviews_cleaned.csv", "reports/metrics/dataset_verification.json",
          "reports/metrics/preprocessing_summary.json", "sql/schema.sql", "sql/analysis_queries.sql"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def profile(db: Path) -> dict:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    objs = con.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name").fetchall()
    out = {"schema_objects": {f"{t}:{n}": hashlib.sha256(" ".join((s or "").split()).encode()).hexdigest()[:16] for t, n, s in objs},
           "user_version": con.execute("PRAGMA user_version").fetchone()[0], "counts": {}, "content_digest": {}}
    for t, n, _ in objs:
        if t in ("table", "view"):
            out["counts"][n] = con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]
        if t == "table" and n != "etl_metadata":
            # Sıra bağımsız içerik özeti: satırların SHA-256'larının XOR'u yerine sıralı birleşimi.
            rows = sorted(hashlib.sha256(repr(r).encode("utf-8")).hexdigest() for r in con.execute(f'SELECT * FROM "{n}"'))
            out["content_digest"][n] = hashlib.sha256("".join(rows).encode()).hexdigest()
    out["etl_metadata"] = dict(con.execute("SELECT key, value FROM etl_metadata").fetchall())
    out["integrity"] = con.execute("PRAGMA integrity_check").fetchone()[0]
    out["foreign_key_errors"] = len(con.execute("PRAGMA foreign_key_check").fetchall())
    con.close()
    return out


def main() -> int:
    from sentimenttr import etl, splitting

    prod_hash_before = sha256(PROD_DB)
    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT)
    for rel in INPUTS:
        dst = TMP_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    started = time.perf_counter()
    etl.run_etl(project_root=TMP_ROOT)
    # G06: bölme ataması aynı geçici kökte (üretimdeki DB, G05 + G06 sonrası hâlidir).
    splitting.run_splitting(project_root=TMP_ROOT)
    elapsed = time.perf_counter() - started
    repro_db = TMP_ROOT / "data" / "database" / "reviews.db"
    prod, repro = profile(PROD_DB), profile(repro_db)
    prod_hash_after = sha256(PROD_DB)
    meta_diff = {k: (prod["etl_metadata"].get(k), repro["etl_metadata"].get(k))
                 for k in set(prod["etl_metadata"]) | set(repro["etl_metadata"])
                 if prod["etl_metadata"].get(k) != repro["etl_metadata"].get(k)}
    result = {
        "komut": "python scripts/etl_reproduction_g41.py",
        "gecici_kok": str(TMP_ROOT.relative_to(ROOT)),
        "sure_s": round(elapsed, 1),
        "uretim_db_sha256_once": prod_hash_before, "uretim_db_sha256_sonra": prod_hash_after,
        "uretim_db_degismedi": prod_hash_before == prod_hash_after,
        "sema_ayni_bosluk_normalize": prod["schema_objects"] == repro["schema_objects"],
        "sema_notu": "Üretim DB'si G06 öncesi şemayla oluşturulup ALTER TABLE ile split sütunu eklenmiştir; güncel schema.sql split'i satır içinde tanımlar. Ham SQL metni yalnızca boşlukta farklıdır.",
        "user_version": [prod["user_version"], repro["user_version"]],
        "sayimlar_ayni": prod["counts"] == repro["counts"],
        "sayimlar": prod["counts"],
        "tablo_icerigi_ayni": {t: prod["content_digest"][t] == repro["content_digest"].get(t) for t in prod["content_digest"]},
        "etl_metadata_farklari": meta_diff,
        "butunluk": [prod["integrity"], repro["integrity"]],
        "yabanci_anahtar_hatasi": [prod["foreign_key_errors"], repro["foreign_key_errors"]],
        "uretilen_db_sha256": sha256(repro_db),
        "not": "Dosya düzeyinde SHA-256 eşitliği beklenmez (SQLite sayfa düzeni/zaman); eşdeğerlik şema + sayım + "
               "sıra bağımsız satır özetleriyle doğrulanır. Ham CSV ve işlenmiş CSV kopyaları kullanıldı; asıllarına dokunulmadı.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    manifest_new = TMP_ROOT / "data" / "processed" / "split_manifest.csv"
    result["split_manifest_sha256_ayni"] = sha256(manifest_new) == sha256(ROOT / "data" / "processed" / "split_manifest.csv")
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = (result["split_manifest_sha256_ayni"] and result["uretim_db_degismedi"] and result["sema_ayni_bosluk_normalize"] and result["sayimlar_ayni"]
          and all(result["tablo_icerigi_ayni"].values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
