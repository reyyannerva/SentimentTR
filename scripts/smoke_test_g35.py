"""G35 yerel duman testi — Colab paketini açar ve koşucuyu küçük, rastgele başlatılmış bir BERT ile CPU'da çalıştırır.

Bu test GPU eğitimi DEĞİLDİR; skorlar anlamsızdır. Denetlenenler:
1. Paket bütünlüğü (SHA-256, test yokluğu, etiket eşlemesi, çakışma).
2. Üç başlık türünün (3 sınıf, hiyerarşik, çok görevli CORAL) uçtan uca eğitim–değerlendirme–kayıt akışı.
3. Süre bütçesiyle kesilen bir deneyin kontrol noktasından devam ettirilmesi ve kesintisiz koşuyla AYNI sonucu vermesi.
4. Tamamlanmış deneyin yeniden çalıştırmada atlanması; uyumsuz yapılandırmanın reddedilmesi.
5. Sonuç ZIP'inin dışa aktarımı ve yerel içe aktarma doğrulaması (SHA + metriklerin yerel etiketlerle yeniden hesabı).

Çıktı: reports/metrics/g35_duman_testi.json (metin içermez). Geçici dosyalar .tmp/g35_duman/ altında kalır.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentimenttr import config  # noqa: E402
from sentimenttr.research import checkpointing as ckpt  # noqa: E402
from sentimenttr.research import colab_package, figures, result_import, runner  # noqa: E402
from sentimenttr.research.experiments import profile_configs  # noqa: E402

WORK = config.LOCAL_TMP_DIR / "g35_duman"
TOKENIZER = config.MODELS_DIR / "g092" / "T02" / "tokenizer"
TINY = {"model_id": runner.TINY_MODEL, "model_revision": None, "monitor_size": 128, "eval_batch_size": 256,
        "log_every": 10}


def main() -> int:
    import torch

    torch.set_num_threads(8)
    started = time.time()
    if WORK.exists():
        shutil.rmtree(WORK)
    pkg_dir = WORK / "paket"
    zip_path = colab_package.OUT_DIR / f"{colab_package.PACKAGE_NAME}.zip"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(pkg_dir)
    report: dict = {"package_zip_sha256": runner.sha256_file(zip_path), "gpu_training": False,
                    "note": "Küçük rastgele BERT (2 katman, 32 boyut), CPU. Skorlar anlamsızdır; yalnızca boru hattı denetimi."}
    report["package_validation"] = runner.validate_package(pkg_dir)
    out = WORK / "sonuclar"
    logs: list[str] = []
    log = lambda m: (logs.append(m), print(m, flush=True))  # noqa: E731

    # 2) SMOKE_TEST profili (A01, F01, G01) — küçük model
    table = runner.run_profile("SMOKE_TEST", pkg_dir, out, allow_cpu=True, tokenizer_path=str(TOKENIZER),
                               config_overrides=TINY, log=log)
    report["smoke_profile"] = table.to_dict(orient="records")
    report["smoke_completed"] = int(len(table))

    # 3) Kesinti + devam ettirme deterministikliği (A01, aynı alt küme)
    frames = runner.load_frames(pkg_dir)
    fp = "duman-parmak-izi"
    base = profile_configs("SMOKE_TEST")[0]
    for k, v in TINY.items():
        setattr(base, k, v)
    base.checkpoint_every_steps = 5
    base.evals_per_epoch = 2
    import copy

    straight = copy.deepcopy(base)
    straight.experiment_id = "DEVAM-KESINTISIZ"
    resumed = copy.deepcopy(base)
    resumed.experiment_id = "DEVAM-KESINTILI"
    r1 = runner.train_one(straight, frames, WORK / "devam", data_fingerprint=fp, allow_cpu=True,
                          tokenizer_path=str(TOKENIZER), log=log)
    interrupted = False
    try:   # deney başına süre sınırı (imzaya girmez) ilk adımlarda dolar → kontrol noktası yazılır
        cut = copy.deepcopy(resumed)
        cut.max_minutes = 0.002
        runner.train_one(cut, frames, WORK / "devam", data_fingerprint=fp, allow_cpu=True,
                         tokenizer_path=str(TOKENIZER), log=log)
    except runner.BudgetExhausted as exc:
        interrupted = True
        log(str(exc))
    state = ckpt.read_trainer_state(WORK / "devam" / resumed.experiment_id)
    r2 = runner.train_one(resumed, frames, WORK / "devam", data_fingerprint=fp, allow_cpu=True,
                          tokenizer_path=str(TOKENIZER), log=log)
    a = np.load(WORK / "devam" / straight.experiment_id / "logits_val.npy")
    b = np.load(WORK / "devam" / resumed.experiment_id / "logits_val.npy")
    report["resume"] = {"interrupted": interrupted, "interrupted_at_step": state["step"] if state else None,
                        "max_abs_logit_diff": float(np.abs(a - b).max()),
                        "identical_predictions": bool((a.argmax(1) == b.argmax(1)).all()),
                        "same_best_step": r1["best_step"] == r2["best_step"]}
    # 4) Atlama ve uyumsuzluk reddi
    again = runner.train_one(straight, frames, WORK / "devam", data_fingerprint=fp, allow_cpu=True,
                             tokenizer_path=str(TOKENIZER), log=log)
    changed = copy.deepcopy(straight)
    changed.learning_rate = 1e-3
    try:
        runner.train_one(changed, frames, WORK / "devam", data_fingerprint=fp, allow_cpu=True,
                         tokenizer_path=str(TOKENIZER), log=log)
        rejected = False
    except ckpt.IncompatibleCheckpoint:
        rejected = True
    report["skip_completed"] = bool(again.get("skipped"))
    report["incompatible_rejected"] = rejected
    # GPU yokken uzun eğitimin reddedildiği
    try:
        runner.train_one(copy.deepcopy(base), frames, WORK / "gpu_yok", data_fingerprint=fp, allow_cpu=False,
                         tokenizer_path=str(TOKENIZER), log=log)
        report["refuses_cpu_training"] = not torch.cuda.is_available() and False
    except RuntimeError as exc:
        report["refuses_cpu_training"] = "GPU bulunamadı" in str(exc)

    # 4b) Tüm ailelerin kod yolları (örnekleme, kayıplar, gürültü ağırlığı, LLRD, dondurma, F02, CE5)
    from sentimenttr.research import experiments as ex

    coverage = {}
    for eid in ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "C02", "C03", "C04", "C05", "C06", "C08", "C09", "C10",
                "D01", "D02", "D04", "F02", "G02", "I01", "I02"]:
        c = ex.get(eid)
        for k, v in {**TINY, "train_fraction": 0.01, "max_epochs": 2 if eid in ("B07", "D02") else 1,
                     "max_len": 32, "monitor_size": 64, "evals_per_epoch": 1}.items():
            setattr(c, k, v)
        c.experiment_id = f"{eid}-KAPSAM"
        if eid == "D04":
            c.freeze_embeddings, c.freeze_layers = True, 1
        try:
            r = runner.train_one(c, frames, WORK / "kapsam", data_fingerprint=fp, allow_cpu=True,
                                 tokenizer_path=str(TOKENIZER), log=lambda m: None)
            v = r["metrics"]["validation"]
            coverage[eid] = {"ok": bool(np.isfinite(v["log_loss"])), "frozen_parameters": r["training"]["frozen_parameters"],
                             "sampling_effective_distribution": r["training"]["sampling"][-1]["effective_distribution"]}
        except Exception as exc:  # noqa: BLE001
            coverage[eid] = {"ok": False, "error": str(exc)[:300]}
    mc = ex.get("G01")
    mc.head = "multitask_ce5"
    for k, v in {**TINY, "train_fraction": 0.01, "max_epochs": 1, "max_len": 32, "monitor_size": 64}.items():
        setattr(mc, k, v)
    mc.experiment_id = "CE5-KAPSAM"
    r = runner.train_one(mc, frames, WORK / "kapsam", data_fingerprint=fp, allow_cpu=True, tokenizer_path=str(TOKENIZER),
                         log=lambda m: None)
    coverage["multitask_ce5"] = {"ok": "stars_validation" in r["metrics"]}
    report["family_coverage"] = coverage
    report["family_coverage_all_ok"] = all(v["ok"] for v in coverage.values())
    log(f"Aile kapsamı: {sum(v['ok'] for v in coverage.values())}/{len(coverage)} kod yolu çalıştı")

    # 5) Şekiller, dışa aktarım ve yerel içe aktarma
    fig_dir = WORK / "sekiller"
    paths = figures.all_figures(out, fig_dir, counts={k: v for k, v in report["package_validation"]["class_counts"].items()})
    report["figures"] = [p.name for p in paths]
    exported = runner.export_results(out, WORK / "sentimenttr_g35_sonuclar.zip", include_weights=["A01-SMOKE"],
                                     figures_dir=fig_dir)
    report["export"] = {k: exported[k] for k in ("files", "bytes")}
    extracted = result_import.extract(Path(exported["zip"]), root=WORK / "ice_aktarim")
    verified = result_import.verify(extracted)
    report["import_verification"] = {"ok": verified["ok"], "problems": verified["problems"],
                                     "experiments": sorted(verified["experiments"])}
    report["seconds"] = round(time.time() - started, 1)
    report["passed"] = bool(report["smoke_completed"] == 3 and report["resume"]["interrupted"]
                            and report["resume"]["identical_predictions"] and report["skip_completed"]
                            and report["incompatible_rejected"] and report["refuses_cpu_training"]
                            and report["family_coverage_all_ok"]
                            and verified["ok"])
    out_json = config.METRICS_DIR / "g35_duman_testi.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("resume", "skip_completed", "incompatible_rejected",
                                             "refuses_cpu_training", "import_verification", "family_coverage_all_ok",
                                             "seconds", "passed")},
                     ensure_ascii=False, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
