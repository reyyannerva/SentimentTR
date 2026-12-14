"""G80 — korunan artefaktların tam SHA-256 kaydı ve model kaydıyla karşılaştırma.

Çıktı: ``reports/final_evidence/g80_korunan_hashler.json``. Herhangi bir uyuşmazlıkta çıkış kodu 1.
Dosyalar yalnız okunur; hiçbir artefakt değiştirilmez.
"""

from __future__ import annotations

import hashlib
import json
import sys

from sentimenttr import config

ROOT = config.PROJECT_ROOT
OUT = ROOT / "reports" / "final_evidence" / "g80_korunan_hashler.json"


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    reg = json.loads((ROOT / "reports/metrics/final_model_registry.json").read_text(encoding="utf-8"))
    rows, ok = [], True
    for rel, expected in reg["artifact_sha256"].items():
        p = ROOT / reg["artifact_dir"] / rel
        got = sha(p) if p.exists() else None
        rows.append({"dosya": f"{reg['artifact_dir']}/{rel}", "sha256": got, "kayıttaki": expected, "eşleşiyor": got == expected})
        ok &= got == expected
    for rel in ("data/raw/trendyol.csv", "data/processed/reviews_cleaned.csv", "data/database/reviews.db",
                "reports/metrics/final_test_evaluation.json", "reports/metrics/final_model_registry.json",
                "data/export/sentimenttr_g37_colab_paketi.zip", "data/export/sentimenttr_g57_colab_paketi.zip"):
        p = ROOT / rel
        rows.append({"dosya": rel, "sha256": sha(p) if p.exists() else None, "kayıttaki": None, "eşleşiyor": None})
    out = {"not": "T02 dosyaları model kaydıyla karşılaştırıldı; diğerleri G80 anındaki tam özetlerdir (bkz. g70_butunluk "
                  "16 karakterlik önekler).", "t02_tümü_eşleşiyor": bool(ok), "dosyalar": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"T02 eşleşme: {ok}; {len(rows)} dosya")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
