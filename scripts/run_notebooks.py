"""G27 — Defterleri proje çekirdeğiyle baştan sona çalıştırır ve metin içermeyen bir yürütme kaydı yazar.

Çalıştırılmış kopyalar Git dışında ``.tmp/g27/notebooks/`` altına yazılır (çıktılar veri içerebileceği için depodaki
defterler çıktısız tutulur). Defter 03 Colab GPU eğitimi içindir; yerelde çalıştırılmaz, kayıtta nedeniyle belirtilir.

Kullanım:  python scripts/run_notebooks.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / ".tmp" / "g27" / "notebooks"
RECORD = ROOT / "reports" / "metrics" / "g27_defter_calistirma.json"
SKIP = {"03_berturk_gpu_egitimi.ipynb": "Colab T4 GPU eğitim defteri; yerel CPU'da tam eğitim ~5 saat/koşu ve Colab'a "
                                        "özgü hücreler (Drive bağlama) içerir. Aynı eğitim mantığı "
                                        "sentimenttr.finetune modülünde CPU'da ayrıca doğrulandı.",
        "05_ileri_model_optimizasyonu_colab.ipynb": "G35 Colab GPU defteri; GPU yokken ilk kod hücresinde bilinçli olarak "
                                                    "durur (uzun CPU eğitimi engeli). Statik doğrulama: "
                                                    "tests/test_colab_notebook.py; koşucu duman testi: "
                                                    "reports/metrics/g35_duman_testi.json.",
        "06_sentimenttr_advanced_research_colab.ipynb": "G37 Colab GPU araştırma defteri; Colab paket ZIP'ini çalışma "
                                                        "dizininde bekler. Yerel uçtan uca denetim (SMOKE_TEST, küçük "
                                                        "model): scripts/run_notebook_06_local.py → "
                                                        "reports/metrics/g37_defter_yerel_yurutme.json.",
        "07_sentimenttr_final_transfer_learning_colab.ipynb": "G57 Colab GPU transfer öğrenme defteri; Colab paket "
                                                              "ZIP'ini çalışma dizininde bekler. Yerel uçtan uca denetim "
                                                              "(SMOKE_TEST): scripts/run_notebook_07_local.py → "
                                                              "reports/metrics/g57_defter_yerel_yurutme.json."}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        if path.name in SKIP:
            records.append({"notebook": path.name, "status": "çalıştırılmadı", "reason": SKIP[path.name]})
            continue
        nb = nbformat.read(path, as_version=4)
        started = time.perf_counter()
        client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
        status, error = "başarılı", None
        try:
            client.execute()
        except CellExecutionError as exc:
            status, error = "hata", str(exc).splitlines()[-1][:300]
        code = [c for c in nb.cells if c.cell_type == "code"]
        records.append({
            "notebook": path.name, "status": status, "error": error,
            "seconds": round(time.perf_counter() - started, 1),
            "code_cells": len(code), "executed_cells": sum(1 for c in code if c.get("execution_count")),
            "error_outputs": sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"),
        })
        nbformat.write(nb, OUT_DIR / path.name)
    record = {"stage": "G27 defter yürütme", "kernel": "python3 (proje .venv)", "python": sys.version.split()[0],
              "executed_copies": ".tmp/g27/notebooks (Git dışı)", "run": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "notebooks": records}
    RECORD.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=1))
    return 0 if all(r["status"] != "hata" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
