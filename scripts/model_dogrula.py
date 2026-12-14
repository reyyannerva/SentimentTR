"""Yerleştirilen model dosyalarını model kaydındaki SHA-256 özetleriyle doğrular (yalnız okuma).

Kullanım:
    python scripts/model_dogrula.py

Denetlenen: ``reports/metrics/final_model_registry.json`` içindeki nihai T02 dosyaları (9 dosya). Hafif yedek model
(G091) yerleştirilmişse o da denetlenir; yoksa "yerleştirilmemiş" olarak bildirilir ve sonucu etkilemez.
Çıkış kodu: T02 dosyalarının tümü mevcut ve özetler eşleşiyorsa 0, aksi hâlde 1.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from sentimenttr import config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path = config.PROJECT_ROOT) -> dict:
    registry = json.loads((root / "reports/metrics/final_model_registry.json").read_text(encoding="utf-8"))
    bundle = root / registry["artifact_dir"]
    files = []
    for name, expected in sorted(registry["artifact_sha256"].items()):
        path = bundle / name
        status = "eksik" if not path.is_file() else ("eşleşiyor" if sha256(path) == expected else "UYUŞMUYOR")
        files.append({"dosya": f"{registry['artifact_dir']}/{name}", "durum": status})
    light = registry.get("lightweight_alternative", {})
    light_status = "yerleştirilmemiş"
    if light:
        light_path = root / light["artifact_dir"] / "sentimenttr_model.joblib"
        if light_path.is_file():
            light_status = "eşleşiyor" if sha256(light_path) == light["artifact_sha256"] else "UYUŞMUYOR"
    return {"t02": files, "t02_tamam": all(f["durum"] == "eşleşiyor" for f in files), "hafif_model": light_status}


def main() -> int:
    result = verify()
    for item in result["t02"]:
        print(f"{item['durum']:<10} {item['dosya']}")
    print(f"Hafif yedek model (isteğe bağlı): {result['hafif_model']}")
    if result["t02_tamam"]:
        print("Sonuç: T02 model dosyaları eksiksiz ve özetler kayıtla eşleşiyor.")
        return 0
    print("Sonuç: T02 model dosyaları eksik veya kayıtla uyuşmuyor. Ayrıntılar: docs/model_dosyalari.md")
    return 1


if __name__ == "__main__":
    sys.exit(main())
