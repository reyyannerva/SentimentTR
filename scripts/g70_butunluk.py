"""G70 — korunan artefaktların bütünlük denetimi (yalnız okuma).

Denetlenenler:
- T02 model paketi: ``final_model_registry.json`` içindeki dosya başına SHA-256
- ham veri (kayıt defteri + ETL özeti), işlenmiş veri (ETL özeti), bölümleme atama parmak izi
- dondurulmuş G37 Colab paketi (kendi manifestindeki zip SHA-256)
- korunan izlenen yollarda G58 başlangıç etiketinden bu yana git farkı (defter 06, lab/, research/, uygulama ana sayfaları)

Çıktı: reports/data_centric_research/g70_butunluk.json; herhangi bir uyuşmazlıkta çıkış kodu 1.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pandas as pd

from sentimenttr import config

ROOT = config.PROJECT_ROOT
TAG = "g58-baslangic-kontrol-noktasi"
PROTECTED_TRACKED = ["notebooks/06_sentimenttr_advanced_research_colab.ipynb", "src/sentimenttr/lab", "src/sentimenttr/research",
                     "src/sentimenttr/inference.py", "src/sentimenttr/app/main.py", "src/sentimenttr/app/review_main.py",
                     "src/sentimenttr/human_review.py", "src/sentimenttr/etl.py", "src/sentimenttr/splitting.py",
                     "src/sentimenttr/preprocessing.py", "reports/metrics/final_test_evaluation.json",
                     "reports/metrics/final_model_selection.json", "reports/metrics/final_model_registry.json"]


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    checks = []
    reg = json.loads((config.METRICS_DIR / "final_model_registry.json").read_text(encoding="utf-8"))
    bundle = ROOT / reg["artifact_dir"]
    for name, digest in reg["artifact_sha256"].items():
        checks.append({"öğe": f"T02/{name}", "beklenen": digest[:16], "ok": (bundle / name).exists() and sha(bundle / name) == digest})
    etl = json.loads((config.METRICS_DIR / "etl_summary.json").read_text(encoding="utf-8"))["source"]
    checks.append({"öğe": "data/raw/trendyol.csv", "beklenen": etl["raw_sha256"][:16],
                   "ok": sha(ROOT / "data/raw/trendyol.csv") == etl["raw_sha256"] == reg["dataset"]["raw_sha256"]})
    checks.append({"öğe": "data/processed/reviews_cleaned.csv", "beklenen": etl["processed_sha256"][:16],
                   "ok": sha(ROOT / "data/processed/reviews_cleaned.csv") == etl["processed_sha256"]})
    split = json.loads((config.METRICS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    sm = pd.read_csv(ROOT / "data/processed/split_manifest.csv")
    counts = sm["split"].value_counts().to_dict()
    checks.append({"öğe": "split_manifest bölüm sayıları", "beklenen": "74409/15949/15946",
                   "ok": counts == {"train": 74409, "validation": 15949, "test": 15946}})
    g37 = json.loads((ROOT / "data/export/sentimenttr_g37_colab_paketi.manifest.json").read_text(encoding="utf-8"))
    checks.append({"öğe": "sentimenttr_g37_colab_paketi.zip", "beklenen": g37["zip_sha256"][:16],
                   "ok": sha(ROOT / "data/export/sentimenttr_g37_colab_paketi.zip") == g37["zip_sha256"]})
    diff = subprocess.run(["git", "diff", "--name-only", TAG, "--", *PROTECTED_TRACKED], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.split()
    checks.append({"öğe": f"korunan izlenen yollar ({TAG} → çalışma kopyası)", "beklenen": "fark yok", "ok": not diff,
                   "farklı": diff})
    out = {"denetim": checks, "toplam": len(checks), "geçen": sum(c["ok"] for c in checks),
           "bölümleme_parmak_izi_kayıtlı": split["assignment_fingerprint"][:16]}
    (ROOT / "reports/data_centric_research/g70_butunluk.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                       encoding="utf-8")
    print(f"{out['geçen']}/{out['toplam']} denetim geçti")
    for c in checks:
        if not c["ok"]:
            print("BAŞARISIZ:", c)
    return 0 if out["geçen"] == out["toplam"] else 1


if __name__ == "__main__":
    sys.exit(main())
