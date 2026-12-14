"""G57 Colab paketi — test içermeyen, gizlilik denetimli, SHA-256 manifestli.

Veri dosyaları ve T02 referans log-olasılıkları **G37 paketinden bayt bayt** alınır (G37 ZIP'i yalnız okunur,
değiştirilmez); her biri G37 manifestindeki SHA-256 ile doğrulanır. Böylece bölüm atamaları, etiketler, dev ayrımı ve
veri parmak izi G37/G56 ile birebir aynıdır.

İçerik: ``data/sentimenttr_colab_v1.csv``, ``data/g37_text_views.csv``, ``reference/t02_logp3_{dev,val}.npy``,
``reference/t02_reference.json``, ``reference/g37_kurtarilan_kosular.csv`` (defter çıktısından kurtarılan G37 özetleri),
``src/sentimenttr/{__init__, lab/__init__, lab/metrics, lab/decision, transfer/*}.py``, ``requirements-colab.txt``,
``manifest.json``. Çıktı: ``data/export/sentimenttr_g57_colab_paketi.zip`` (Git dışı) + ``.manifest.json``.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from sentimenttr import config

PACKAGE_NAME = "sentimenttr_g57_colab_paketi"
G37_ZIP = config.DATA_DIR / "export" / "sentimenttr_g37_colab_paketi.zip"
OUT_DIR = config.DATA_DIR / "export"
RECOVERED = config.PROJECT_ROOT / "reports" / "g37_kurtarma" / "g37_kosu_ozeti.csv"
FROM_G37 = ["data/sentimenttr_colab_v1.csv", "data/g37_text_views.csv", "reference/t02_logp3_dev.npy",
            "reference/t02_logp3_val.npy", "reference/t02_reference.json"]
SOURCE_FILES = ["__init__.py", "lab/__init__.py", "lab/metrics.py", "lab/decision.py",
                "transfer/__init__.py", "transfer/data.py", "transfer/budget.py", "transfer/candidates.py",
                "transfer/models.py", "transfer/trainer.py", "transfer/tapt.py", "transfer/evaluation.py",
                "transfer/persist.py", "transfer/selftest.py", "transfer/pipeline.py", "transfer/importer.py"]
REQUIREMENTS = """# G57 Colab GPU ortamı. torch Colab'da CUDA ile kuruludur; yeniden kurulmaz.
# transformers >= 4.51: Qwen3 desteği. Yerel doğrulama 4.57.6 + peft 0.18.1 ile yapıldı; Colab'daki daha yeni
# (5.x) sürüm zorla düşürülmez — uyumluluğu defterdeki GPU bütünlük testi eğitimden önce sınar.
transformers>=4.51
peft>=0.15,<0.19
accelerate>=1.0
safetensors>=0.4.5
scikit-learn>=1.5
scipy>=1.11
pandas>=2.1
matplotlib>=3.8
# bitsandbytes yalnız QLoRA OOM yedeği gerekirse defterde ayrıca kurulur.
"""


class PackageError(RuntimeError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_zip(path: Path) -> dict[str, Any]:
    from sentimenttr.research.colab_package import scan_member
    from sentimenttr.preprocessing import EMAIL_PATTERN, PHONE_PATTERN, URL_PATTERN
    from sentimenttr.transformer_integration import MENTION_PATTERN

    problems, info = [], {}
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        names = set(z.namelist()) - {"manifest.json"}
        if names != set(manifest["files"]):
            problems.append("manifest ile arşiv farklı")
        for n in names:
            data = z.read(n)
            if _sha(data) != manifest["files"].get(n):
                problems.append(f"SHA uyuşmuyor: {n}")
            if not n.endswith(".csv"):
                problems += scan_member(n, data)
        frame = pd.read_csv(io.BytesIO(z.read("data/sentimenttr_colab_v1.csv")), keep_default_na=False)
        views = pd.read_csv(io.BytesIO(z.read("data/g37_text_views.csv")), keep_default_na=False)
    info["splits"] = sorted(set(frame["split"]))
    if "test" in info["splits"]:
        problems.append("test bölümü pakette")
    bad = {"review_id", "product_name", "review_body", "source_row_id"} & (set(frame.columns) | set(views.columns))
    if bad:
        problems.append(f"yasak sütun: {sorted(bad)}")
    residual = 0
    for col in ("cased_masked",):
        s = views[col]
        residual += int(s.str.contains(EMAIL_PATTERN).sum() + s.str.contains(URL_PATTERN).sum()
                        + s.str.contains(PHONE_PATTERN).sum() + s.str.contains(MENTION_PATTERN).sum())
    if residual:
        problems.append(f"maskelenmemiş kişisel kalıp: {residual}")
    info.update({"rows": int(len(frame)), "residual_pattern_matches": residual, "problems": problems, "ok": not problems})
    return info


def build(out_dir: Path = OUT_DIR, g37_zip: Path = G37_ZIP) -> dict[str, Any]:
    if not Path(g37_zip).exists():
        raise PackageError(f"G37 paketi bulunamadı: {g37_zip}")
    members: dict[str, bytes] = {}
    with zipfile.ZipFile(g37_zip) as z:
        g37_manifest = json.loads(z.read("manifest.json"))
        for name in FROM_G37:
            data = z.read(name)
            if _sha(data) != g37_manifest["files"][name]:
                raise PackageError(f"G37 paketindeki {name} manifestle uyuşmuyor")
            members[name] = data
    if not RECOVERED.exists():
        raise PackageError("Kurtarılan G37 koşu özeti yok: önce scripts/g57_g37_kurtarma.py çalıştırın.")
    members["reference/g37_kurtarilan_kosular.csv"] = RECOVERED.read_bytes()
    members["requirements-colab.txt"] = REQUIREMENTS.encode("utf-8")
    src_root = Path(__file__).resolve().parents[1]
    for rel in SOURCE_FILES:
        members[f"src/sentimenttr/{rel}"] = (src_root / rel).read_bytes()
    manifest = {
        "package": PACKAGE_NAME, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": {n: _sha(d) for n, d in sorted(members.items())},
        "test_records": 0, "label_map": g37_manifest["label_map"], "counts": g37_manifest["counts"],
        "dev_holdout": g37_manifest["dev_holdout"], "data_csv_sha256": g37_manifest["data_csv_sha256"],
        "assignment_fingerprint": g37_manifest["assignment_fingerprint"], "derived_from": "sentimenttr_g37_colab_paketi.zip",
        "g37_zip_sha256": _sha(Path(g37_zip).read_bytes()),
        "star_to_label": g37_manifest["star_to_label"],
        "excluded": g37_manifest["excluded"] + ["G37 kod tabanı (lab.trainer vb.) — G57 bağımsız modül kullanır"],
        "privacy_note": g37_manifest["privacy_note"], "dataset_license_note": g37_manifest["dataset_license_note"],
    }
    members["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{PACKAGE_NAME}.zip"
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(members.items()):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)
    check = verify_zip(tmp)
    if not check["ok"]:
        tmp.unlink()
        raise PackageError(f"Paket denetimi başarısız: {check['problems']}")
    tmp.replace(zip_path)
    summary = {"zip": zip_path.relative_to(config.PROJECT_ROOT).as_posix(), "zip_sha256": _sha(zip_path.read_bytes()),
               "zip_bytes": zip_path.stat().st_size, "verification": check,
               "manifest": {k: v for k, v in manifest.items() if k != "files"}, "file_sha256": manifest["files"]}
    (out_dir / f"{PACKAGE_NAME}.manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    s = build()
    print(json.dumps({k: s[k] for k in ("zip", "zip_sha256", "zip_bytes")}, ensure_ascii=False))
    print("Denetim:", "GEÇTİ" if s["verification"]["ok"] else s["verification"]["problems"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
