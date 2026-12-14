"""G37 — 06 defterinin yerel kod yolu denetimi.

Defterin bir KOPYASI, küçük rastgele başlatılmış bir BERT ile CPU'da (SENTIMENTTR_NB_YEREL_TEST=1) uçtan uca
çalıştırılır: paket SHA-256 doğrulaması, veri analizleri, SMOKE_TEST profili, tüm analiz bölümleri ve sonuç dışa
aktarımı. Teslim edilen defter değişmez (çıktısız kalır). Skorlar anlamsızdır; bu bir GPU eğitimi değildir.

Çıktı: .tmp/g37_defter/ (yürütülmüş kopya + sonuçlar), reports/metrics/g37_defter_yerel_yurutme.json
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "06_sentimenttr_advanced_research_colab.ipynb"
WORK = ROOT / ".tmp" / "g37_defter"


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    os.environ.update({"SENTIMENTTR_NB_YEREL_TEST": "1", "SENTIMENTTR_NB_BASE": str(WORK),
                       "SENTIMENTTR_NB_ZIP": str(ROOT / "data" / "export" / "sentimenttr_g37_colab_paketi.zip"),
                       "SENTIMENTTR_NB_TOKENIZER": str(ROOT / "artifacts" / "models" / "g092" / "T02" / "tokenizer"),
                       "PYTHONIOENCODING": "utf-8"})
    nb = nbformat.read(NB, as_version=4)
    t0 = time.time()
    client = NotebookClient(nb, timeout=1800, kernel_name="python3", allow_errors=True, resources={"metadata": {"path": str(WORK)}})
    error = None
    try:
        client.execute()
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[-3000:]}"
    nbformat.write(nb, WORK / "06_yurutulmus_yerel.ipynb")
    code = [c for c in nb.cells if c.cell_type == "code"]
    ran = [c for c in code if c.get("execution_count")]
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    for c in code:
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                print("HATA hücresi:", c.source[:120].replace("\n", " | "), "→", o["ename"], o["evalue"][:300])
    zips = sorted(p.name for p in WORK.glob("g37_sonuclar_*.zip"))
    rep = {"notebook": NB.relative_to(ROOT).as_posix(), "code_cells": len(code), "executed_cells": len(ran),
           "errors": [f"{e['ename']}: {e['evalue']}" for e in errors], "client_error": error,
           "seconds": round(time.time() - t0, 1), "result_zips": zips,
           "figures": len(list((WORK / "g37_figurler").glob("*.png"))),
           "note": "Küçük rastgele model, CPU, SMOKE_TEST. Skorlar anlamsızdır; GPU eğitimi değildir.",
           "ok": error is None and not errors and len(ran) == len(code) and bool(zips)}
    (ROOT / "reports" / "metrics" / "g37_defter_yerel_yurutme.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
