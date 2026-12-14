"""G57 uçtan uca CPU duman testi (küçük rastgele modeller; skorlar anlamsızdır).

1. G57 paketi geçici klasöre açılır, manifest SHA-256'ları doğrulanır.
2. Ayrı bir süreçte, **yalnız paketin içindeki kaynak kodla** (PYTHONPATH = paket/src) ``pipeline.run`` SMOKE_TEST
   profiliyle koşar: bütünlük testleri → S1 (TAPT + küçük kodlayıcı) → S2 (küçük kod çözücü + LoRA) → füzyon →
   ara paketler + son paket.
3. Son paket ve ara paketler yerel içe aktarıcıyla (yol geçişi korumalı çıkarma + SHA + yeniden hesap) doğrulanır.
Sonuç: ``reports/metrics/g57_duman_testi.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUNNER = r"""
import json, sys
from pathlib import Path
import sentimenttr.transfer as T
assert str(Path(T.__file__).resolve()).startswith(str(Path(sys.argv[1]).resolve())), T.__file__
from sentimenttr.transfer.pipeline import Settings, run
s = Settings(profile="SMOKE_TEST", package_dir=Path(sys.argv[1]), out_root=Path(sys.argv[2]), download=False, live=False,
             smoke_sizes={"fit": 600, "dev": 300, "val": 300})
out = run(s)
print("SUMMARY_JSON=" + json.dumps({"outcomes": out["outcomes"], "final": out["final_package"],
                                    "budget_spent": out["budget"]["spent_min"]}, default=str))
"""


def main() -> int:
    import numpy as np

    from sentimenttr.transfer import importer
    from sentimenttr.transfer.data import load_frames, subsample

    t0 = time.time()
    pkg = ROOT / "data" / "export" / "sentimenttr_g57_colab_paketi.zip"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        with zipfile.ZipFile(pkg) as z:
            z.extractall(d / "paket")
        frames_full, manifest, fp = load_frames(d / "paket")  # SHA doğrulaması dahil
        env = {**os.environ, "PYTHONPATH": str(d / "paket" / "src"), "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-c", RUNNER, str(d / "paket"), str(d / "out")], capture_output=True,
                              text=True, encoding="utf-8", env=env, cwd=str(d), timeout=1200)
        log_tail = proc.stdout[-6000:]
        if proc.returncode != 0:
            print(proc.stdout[-4000:], proc.stderr[-4000:])
            raise SystemExit("Duman testi boru hattı başarısız.")
        summ = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("SUMMARY_JSON="))[13:])
        warnings_seen = [ln for ln in proc.stderr.splitlines() if "Warning" in ln]
        sched_warn = [ln for ln in proc.stderr.splitlines() if "lr_scheduler.step()" in ln]
        zips = sorted((d / "out" / "paketler").glob("*.zip"))
        frames = subsample(frames_full, {"fit": 600, "dev": 300, "val": 300})
        ref_dev = np.load(d / "paket" / "reference" / "t02_logp3_dev.npy")
        ref_val = np.load(d / "paket" / "reference" / "t02_logp3_val.npy")
        pos_dev = np.searchsorted(frames_full["dev"]["sample_index"].to_numpy(), frames["dev"]["sample_index"].to_numpy())
        pos_val = np.searchsorted(frames_full["val"]["sample_index"].to_numpy(), frames["val"]["sample_index"].to_numpy())
        imp = importer.import_zips([z for z in zips if "sonuclar" in z.name], target_root=d / "ice", reps=200, frames=frames,
                                   t02=(ref_dev[pos_dev], ref_val[pos_val]), report_path=None)
        imp_ara = importer.import_zips([z for z in zips if "_ara_" in z.name], target_root=d / "ice_ara", reps=200,
                                       frames=frames, t02=(ref_dev[pos_dev], ref_val[pos_val]), report_path=None)
        result = {
            "ok": True, "seconds": round(time.time() - t0, 1), "package_sha256_verified": True,
            "ran_from_package_src_only": True, "data_fingerprint": fp[:12],
            "pipeline_outcomes": summ["outcomes"], "budget_spent_min": summ["budget_spent"],
            "packages": [{"name": z.name, "mb": round(z.stat().st_size / 1e6, 3)} for z in zips],
            "import_final_runs": sorted(imp["runs"]), "import_intermediate_runs": sorted(imp_ara["runs"]),
            "recompute_mismatch": any(v["recompute_mismatch"] for v in {**imp["runs"], **imp_ara["runs"]}.values()),
            "scheduler_order_warnings": sched_warn, "other_warnings_count": len(warnings_seen),
            "note": "Küçük rastgele modeller ve 600/300/300 kayıtlık alt küme: skorlar anlamsızdır; yalnız boru hattı, "
                    "kalıcılık, paket ve içe aktarma doğrulanır. GPU'ya özgü davranış (fp16 ölçekleyici gerçek taşması, "
                    "Qwen3/XLM-R yükleme, bellek, hız) burada doğrulanmaz.",
            "log_tail": log_tail.splitlines()[-25:],
        }
    result["ok"] = (not result["recompute_mismatch"] and not sched_warn and
                    all(v.get("status") == "tamamlandı" for v in result["pipeline_outcomes"].values()))
    out = ROOT / "reports" / "metrics" / "g57_duman_testi.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "log_tail"}, ensure_ascii=False, indent=1, default=str))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
