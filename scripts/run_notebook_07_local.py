"""G57 — 07 defterinin yerel kod yolu denetimi (CPU, SMOKE_TEST, küçük rastgele modeller; GPU eğitimi DEĞİLDİR).

Defterin bir KOPYASI ``SENTIMENTTR_NB_PROFIL=SMOKE_TEST`` ile uçtan uca çalıştırılır: paket SHA-256 doğrulaması,
bağımlılık denetimi, T02 referansı, kurtarılan G37 tablosu, bütünlük testleri, iki küçük aday, füzyon, ara/son paket,
sonuç tablosu ve yorum hücreleri. Teslim edilen defter çıktısız kalır. Skorlar anlamsızdır.

Çıktı: .tmp/g57_defter/ (yürütülmüş kopya + sonuçlar), reports/metrics/g57_defter_yerel_yurutme.json
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "07_sentimenttr_final_transfer_learning_colab.ipynb"
WORK = ROOT / ".tmp" / "g57_defter"


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    os.environ.update({"SENTIMENTTR_NB_PROFIL": "SMOKE_TEST", "PYTHONIOENCODING": "utf-8",
                       "SENTIMENTTR_NB_ZIP": str(ROOT / "data" / "export" / "sentimenttr_g57_colab_paketi.zip")})
    nb = nbformat.read(NB, as_version=4)
    t0 = time.time()
    client = NotebookClient(nb, timeout=1800, kernel_name="python3", allow_errors=True,
                            resources={"metadata": {"path": str(WORK)}})
    client.execute()
    errors, warnings_out = [], []
    for i, c in enumerate(nb.cells):
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                errors.append({"cell": i, "ename": o["ename"], "evalue": o["evalue"][:300]})
            if o.get("output_type") == "stream" and o.get("name") == "stderr":
                warnings_out.append({"cell": i, "text": o["text"][:400]})
    nbformat.write(nb, WORK / "07_yurutulmus_kopya.ipynb")
    out_root = WORK / "g57_sonuclar"
    res = {"ok": not errors, "seconds": round(time.time() - t0, 1), "cells": len(nb.cells), "errors": errors,
           "stderr_outputs": warnings_out,
           "packages": sorted(p.name for p in (out_root / "paketler").glob("*.zip")) if (out_root / "paketler").exists() else [],
           "result_table_exists": (out_root / "sonuc_tablosu.csv").exists(),
           "note": "CPU, SMOKE_TEST, küçük rastgele modeller: kod yolu denetimi; skorlar anlamsızdır, GPU davranışı doğrulanmaz."}
    (ROOT / "reports" / "metrics" / "g57_defter_yerel_yurutme.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
