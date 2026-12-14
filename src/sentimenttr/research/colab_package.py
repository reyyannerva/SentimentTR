"""G35 — gizlilik denetimli, test içermeyen Colab eğitim paketi.

Çıktı: ``data/export/sentimenttr_g35_colab_paketi.zip`` (Git dışı; ``*.zip`` yok sayılır) ve yanında manifest.

İçerik:

* ``data/sentimenttr_colab_v1.csv`` — G09.2'de onaylanan dışa aktarımın **bayt bayt aynısı** (SHA-256 doğrulanır):
  yalnızca train + validation; ``review_id``, ürün adı, ham metin ve test bölümü yoktur; @kullanıcı adları maskelidir.
* ``data/train_noise_signals.csv`` — yalnızca train satırları için G19 OOF olasılıkları ve şüpheli bayrağı
  (``sample_index`` ile hizalı). Etiket değildir; yalnızca Aile I deneylerinde eğitim ağırlığı olarak kullanılır.
* ``src/sentimenttr/`` — ``config``, ``finetune``, ``calibration`` ve ``research`` alt paketi (gerekli en az kod).
* ``requirements-colab.txt``, ``experiments.json`` (kayıt defteri + profiller), ``manifest.json`` (her dosyanın SHA-256'sı).

Dahil edilmeyenler: özgün test metinleri ve etiketleri, veritabanı, ham CSV, model ağırlıkları, .env / kimlik bilgisi,
yerel mutlak yollar. Paket oluşturulduktan sonra içerik yeniden taranır; bir ihlal bulunursa paket silinir ve hata verilir.
Paket **hiçbir yere yüklenmez**; yükleme kullanıcının açık kararıdır.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from sentimenttr import config
from sentimenttr.finetune import EXPECTED_ASSIGNMENT_FINGERPRINT, EXPECTED_CSV_SHA256, EXPORT_ZIP

PACKAGE_NAME = "sentimenttr_g35_colab_paketi"
OUT_DIR = config.DATA_DIR / "export"
SOURCE_FILES = ["__init__.py", "config.py", "finetune.py", "calibration.py",
                "research/__init__.py", "research/losses.py", "research/sampling.py", "research/heads.py",
                "research/checkpointing.py", "research/selection.py", "research/experiments.py", "research/runner.py",
                "research/colab_package.py", "research/result_import.py", "research/figures.py",
                "visual_style.py"]
NOISE_PARQUET = config.ARTIFACTS_DIR / "evaluation" / "g19" / "oof_etiket_bayraklari.parquet"
REQUIREMENTS_COLAB = """# Colab GPU ortamı için en az bağımlılık. torch Colab'da CUDA ile önceden kuruludur; yeniden kurulmaz.
transformers==4.57.6
safetensors>=0.4.5
scikit-learn>=1.5
scipy>=1.11
pandas>=2.1
matplotlib>=3.8
"""
FORBIDDEN_PATTERNS = {
    "windows_user_path": re.compile(r"[A-Za-z]:\\\\?Users\\\\?", re.IGNORECASE),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.(com|net|org|edu|tr)\b"),
    "secret_assignment": re.compile(r"(api[_-]?key|secret|token|password)\s*=\s*['\"][^'\"]{8,}", re.IGNORECASE),
}


class PackageError(RuntimeError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def approved_csv() -> tuple[bytes, dict[str, Any]]:
    with zipfile.ZipFile(EXPORT_ZIP) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        data = archive.read(manifest["csv_file"])
    if _sha(data) != EXPECTED_CSV_SHA256 or manifest["assignment_fingerprint"] != EXPECTED_ASSIGNMENT_FINGERPRINT:
        raise PackageError("Onaylı dışa aktarım SHA-256 / parmak izi eşleşmiyor.")
    if manifest["test_records"] != 0:
        raise PackageError("Onaylı dışa aktarımda test kaydı var.")
    return data, manifest


def noise_signals(export: pd.DataFrame) -> pd.DataFrame:
    """G19 OOF sinyallerini (review_id) export train satırlarına (sample_index) hizalar ve metin eşitliğini doğrular."""
    from sentimenttr.transformer_integration import mask_mentions

    flags = pd.read_parquet(NOISE_PARQUET)
    with sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True) as con:
        train_db = pd.read_sql_query("SELECT review_id, clean_text, sentiment_label FROM silver_reviews "
                                     "WHERE split = 'train' ORDER BY review_id", con)
    train_x = export[export["split"] == "train"].sort_values("sample_index").reset_index(drop=True)
    if len(train_db) != len(train_x) or len(flags) != len(train_x):
        raise PackageError("Train satır sayıları uyuşmuyor.")
    if not (train_db["clean_text"].map(mask_mentions).to_numpy() == train_x["text"].to_numpy()).all():
        raise PackageError("review_id sırası ile export sample_index sırası metin düzeyinde eşleşmiyor.")
    merged = train_db[["review_id", "sentiment_label"]].merge(flags, on="review_id", how="left", validate="one_to_one",
                                                                suffixes=("", "_flag"))
    if merged["p_olumsuz"].isna().any() or not (merged["sentiment_label"] == merged["sentiment_label_flag"]).all():
        raise PackageError("OOF bayrakları train kayıtlarıyla hizalanamadı.")
    return pd.DataFrame({"sample_index": train_x["sample_index"].to_numpy(),
                         "oof_p0": merged["p_olumsuz"].round(4).to_numpy(),
                         "oof_p1": merged["p_notr"].round(4).to_numpy(),
                         "oof_p2": merged["p_olumlu"].round(4).to_numpy(),
                         "oof_flagged": merged["is_flagged"].astype(int).to_numpy()})


def registry_json() -> str:
    from sentimenttr.research import experiments as ex

    return json.dumps({
        "registry": [{**e["config"].to_dict(), "priority": e["priority"], "status": e["status"]} for e in ex.REGISTRY],
        "previous": ex.PREVIOUS, "rejected": ex.REJECTED,
        "profiles": {k: {kk: vv for kk, vv in v.items()} for k, v in ex.PROFILES.items()},
        "default_profile": ex.DEFAULT_PROFILE,
    }, ensure_ascii=False, indent=1)


def scan_member(name: str, data: bytes) -> list[str]:
    problems = []
    lowered = name.lower()
    if any(s in lowered for s in (".env", "credential", "secret", ".db", ".sqlite", "test_")):
        problems.append(f"yasak dosya adı: {name}")
    if name.endswith((".py", ".txt", ".json", ".md")):
        text = data.decode("utf-8", errors="replace")
        for label, pattern in FORBIDDEN_PATTERNS.items():
            if pattern.search(text):
                problems.append(f"{name}: {label}")
    return problems


def verify_zip(path: Path) -> dict[str, Any]:
    """Paket içeriğini yeniden tarar: manifest SHA'ları, test bölümü yokluğu, gizli/yerel bilgi yokluğu."""
    problems, info = [], {}
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        names = set(archive.namelist()) - {"manifest.json"}
        if names != set(manifest["files"]):
            problems.append(f"manifest ile arşiv içeriği farklı: {sorted(names ^ set(manifest['files']))[:5]}")
        for name in names:
            data = archive.read(name)
            if _sha(data) != manifest["files"].get(name):
                problems.append(f"SHA uyuşmuyor: {name}")
            problems += scan_member(name, data)
        frame = pd.read_csv(io.BytesIO(archive.read("data/sentimenttr_colab_v1.csv")), keep_default_na=False)
        info["splits"] = sorted(frame["split"].unique())
        if "test" in info["splits"]:
            problems.append("test bölümü pakette")
        forbidden_cols = {"review_id", "product_name", "review_body", "source_row_id"} & set(frame.columns)
        if forbidden_cols:
            problems.append(f"yasak sütunlar: {sorted(forbidden_cols)}")
        info["rows"] = len(frame)
    info["problems"] = problems
    info["ok"] = not problems
    return info


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    csv_bytes, export_manifest = approved_csv()
    export = pd.read_csv(io.BytesIO(csv_bytes), keep_default_na=False)
    noise = noise_signals(export)
    src_root = Path(__file__).resolve().parents[1]
    members: dict[str, bytes] = {"data/sentimenttr_colab_v1.csv": csv_bytes,
                                 "data/train_noise_signals.csv": noise.to_csv(index=False).encode("utf-8"),
                                 "requirements-colab.txt": REQUIREMENTS_COLAB.encode("utf-8"),
                                 "experiments.json": registry_json().encode("utf-8")}
    for rel in SOURCE_FILES:
        members[f"src/sentimenttr/{rel}"] = (src_root / rel).read_bytes()
    manifest = {
        "package": PACKAGE_NAME, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": {name: _sha(data) for name, data in sorted(members.items())},
        "data_csv_sha256": EXPECTED_CSV_SHA256, "assignment_fingerprint": EXPECTED_ASSIGNMENT_FINGERPRINT,
        "test_records": 0,
        "counts": export_manifest["counts"], "dev_holdout": export_manifest["dev_holdout"],
        "label_map": export_manifest["label_map"], "star_to_label": {"1": "Olumsuz", "2": "Olumsuz", "3": "Nötr", "4": "Olumlu", "5": "Olumlu"},
        "privacy_scan": export_manifest["privacy_scan"],
        "noise_signals": {"records": int(len(noise)), "flagged": int(noise["oof_flagged"].sum()),
                          "source": "G19 Confident Learning, 5 katlı grup-ayrık OOF TF-IDF LR (yalnızca train)",
                          "usage": "Yalnızca Aile I eğitim ağırlığı; etiketler değiştirilmez"},
        "excluded": ["özgün test bölümü (metin ve etiket)", "review_id / source_row_id / ürün adı / ham metin",
                     "SQLite veritabanı ve ham CSV", "model ağırlıkları", ".env ve kimlik bilgileri", "yerel mutlak yollar"],
        "dataset_license_note": ("Kaggle 'Trendyol Product Reviews and Ratings Dataset' (alpsencerzdemir). Paket yalnızca "
                                 "kullanıcının kendi Colab oturumunda eğitim içindir; herkese açık paylaşılmamalıdır."),
    }
    members["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{PACKAGE_NAME}.zip"
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))   # deterministik arşiv
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    check = verify_zip(tmp)
    if not check["ok"]:
        tmp.unlink()
        raise PackageError(f"Paket gizlilik/bütünlük denetimini geçemedi: {check['problems']}")
    tmp.replace(zip_path)
    summary = {"zip": zip_path.relative_to(config.PROJECT_ROOT).as_posix(), "zip_sha256": _sha(zip_path.read_bytes()),
               "zip_bytes": zip_path.stat().st_size, "verification": check, "manifest": manifest}
    (out_dir / f"{PACKAGE_NAME}.manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    summary = build()
    print(json.dumps({k: summary[k] for k in ("zip", "zip_sha256", "zip_bytes")}, ensure_ascii=False))
    print("Denetim:", "GEÇTİ" if summary["verification"]["ok"] else summary["verification"]["problems"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
