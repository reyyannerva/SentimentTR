"""G37 yerel duman testi — Colab paketini açar ve G37 eğiticisini küçük, RASTGELE başlatılmış bir BERT ile CPU'da
çalıştırır. Bu bir GPU eğitimi DEĞİLDİR ve skorlar model başarısı hakkında hiçbir şey söylemez.

Denetlenenler:
1. Paket bütünlüğü (SHA-256, test yokluğu, etiket eşlemesi, çakışma, görünüm hizası).
2. SMOKE_TEST profili + indirme gerektirmeyen tüm kayıt defteri deneylerinin (D ailesi hariç) uçtan uca akışı:
   tüm başlıklar, kayıplar, dengeleme yöntemleri, SupCon, R-Drop, EMA, MSD, LP-FT, gürültü modları, veri haritası.
3. Bütçe kesintisi → kontrol noktasından devam → kesintisiz koşuyla AYNI log-olasılıklar.
4. Tamamlanmış koşunun yeniden kullanılması; uyumsuz yapılandırmanın reddi; CPU eğitiminin reddi.
5. Planlayıcının pilot → tam eğitim → birleşim aşamaları (sentetik kayıtlarla).
6. Sonuç dışa aktarımı ve yerel içe aktarma (SHA + yerel etiketlerle yeniden hesap) + CPU çıkarım adaptörü.

Çıktı: reports/metrics/g37_duman_testi.json (metin içermez). Geçici dosyalar .tmp/g37_duman/.
"""

from __future__ import annotations

import copy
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
from sentimenttr.lab import importer, package, registry, trainer  # noqa: E402

WORK = config.LOCAL_TMP_DIR / "g37_duman"
TOKENIZER = str(config.MODELS_DIR / "g092" / "T02" / "tokenizer")
TINY = {"model_id": trainer.TINY_MODEL, "model_revision": None, "eval_batch_size": 512, "log_every": 20, "pooling": "pooler"}


def main() -> int:
    import torch

    torch.set_num_threads(8)
    t_start = time.time()
    if WORK.exists():
        shutil.rmtree(WORK)
    pkg = WORK / "paket"
    zip_path = package.OUT_DIR / f"{package.PACKAGE_NAME}.zip"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(pkg)
    rep: dict = {"package_zip_sha256": importer._sha_file(zip_path), "gpu_training": False,
                 "note": "Rastgele başlatılmış 2 katmanlı küçük BERT, CPU. Skorlar anlamsızdır; yalnız kod yolu denetimi."}
    frames, prep, fp = trainer.load_package(pkg)
    rep["package_validation"] = {"rows": prep["rows"], "overlaps": prep["overlaps"], "manifest_files": prep["manifest_files_verified"]}
    logs: list[str] = []
    prog = trainer.Progress(log=lambda m: (logs.append(m), print(m, flush=True)), live=False)
    out = WORK / "sonuclar"

    # 2a) SMOKE_TEST profili
    trainer.run_profile("SMOKE_TEST", frames, out, data_fp=fp, allow_cpu=True, tokenizer_path=TOKENIZER, overrides=TINY,
                        progress=prog, budget_minutes=60)
    # 2b) Diğer tüm indirmesiz deneyler (aynı küçük ayarlarla)
    others = [e["config"].experiment_id for e in registry.REGISTRY
              if e["config"].family != "D" and e["config"].experiment_id not in registry.PROFILES["SMOKE_TEST"]["pilot"]]
    others = [i for i in others if i != "I04"] + ["I04"]          # veri haritası kaynağı (A00-SMOKE) önce hazır
    trainer.run_profile("CUSTOM", frames, out, data_fp=fp, custom_ids=others, custom_stage="smoke", allow_cpu=True,
                        tokenizer_path=TOKENIZER, overrides=TINY, progress=prog, budget_minutes=120)
    table = trainer.results_table(out)
    failed = table[table["durum"] != "completed"]
    rep["code_paths"] = {"completed": int((table["durum"] == "completed").sum()), "failed": failed[["deney", "hata"]].to_dict(orient="records")
                         if len(failed) else [], "experiments": table["deney"].tolist()}

    # 3) Bütçe kesintisi + devam = kesintisiz
    base = registry.with_stage(registry.get("C03"), "smoke", "CUSTOM")
    for k, v in TINY.items():
        setattr(base, k, v)
    base.ema_decay, base.checkpoint_minutes, base.train_fraction = 0.99, 0.0, 0.06
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    a.experiment_id, b.experiment_id = "RES-kesintisiz", "RES-kesintili"
    t0 = time.time()
    trainer.train_run(a, frames, out, data_fp=fp, allow_cpu=True, tokenizer_path=TOKENIZER, progress=prog)
    run_seconds = time.time() - t0
    interrupted = False
    try:
        trainer.train_run(b, frames, out, data_fp=fp, allow_cpu=True, tokenizer_path=TOKENIZER, progress=prog,
                          deadline=time.time() + 0.6 * run_seconds)
    except trainer.BudgetExhausted:
        interrupted = True
    state = json.loads((out / b.experiment_id / "latest" / "trainer_state.json").read_text(encoding="utf-8")) if interrupted else {}
    trainer.train_run(b, frames, out, data_fp=fp, allow_cpu=True, tokenizer_path=TOKENIZER, progress=prog)
    la, lb = np.load(out / a.experiment_id / "logp3_val.npy"), np.load(out / b.experiment_id / "logp3_val.npy")
    rep["resume"] = {"interrupted": interrupted, "interrupted_at_step": state.get("step"),
                     "max_abs_logp_diff": float(np.abs(la - lb).max()), "identical": bool(np.allclose(la, lb, atol=1e-6))}

    # 4) Yeniden kullanım, uyumsuzluk, CPU reddi
    again = trainer.train_run(a, frames, out, data_fp=fp, allow_cpu=True, tokenizer_path=TOKENIZER, progress=prog)
    c = copy.deepcopy(a)
    c.learning_rate = 1e-3
    try:
        trainer.train_run(c, frames, out, data_fp=fp, allow_cpu=True, tokenizer_path=TOKENIZER, progress=prog)
        incompatible_refused = False
    except trainer.IncompatibleRun:
        incompatible_refused = True
    if torch.cuda.is_available():
        cpu_refused = None                                # bu makinede denetlenemez
    else:
        try:
            trainer.train_run(registry.with_stage(registry.get("A00"), "smoke", "X"), frames, WORK / "cpu", data_fp=fp)
            cpu_refused = False
        except RuntimeError as exc:
            cpu_refused = "GPU bulunamadı" in str(exc)
    rep["safety"] = {"completed_run_reused": bool(again.get("reused")), "incompatible_config_refused": incompatible_refused,
                     "cpu_training_refused_without_flag": cpu_refused}

    # 5) Planlayıcı aşamaları (sentetik kayıtlar — eğitim yok)
    def fake(eid, stage, fam, dev):
        return {"experiment_id": eid, "status": "completed",
                "config": {**registry.get(eid.split("-")[0]).to_dict(), "stage": stage, "family": fam},
                "metrics": {"dev": {"macro_f1": dev, "min_class_f1": 0.3, "f1_Olumsuz": 0.7, "f1_Nötr": 0.4, "f1_Olumlu": 0.96}}}
    pil = registry.pilot_ids("QUICK_RESEARCH")
    recs = [fake(f"{i}-P", "pilot", registry.get(i).family, 0.60 + 0.001 * k) for k, i in enumerate(dict.fromkeys(["A00"] + pil))]
    stage2 = registry.plan("QUICK_RESEARCH", recs)
    full_ids = [c.experiment_id for c in stage2 if c.stage == "full"]
    recs2 = recs + [fake(i, "full", registry.get(i).family, 0.70 + (0.01 if i != "A00" else 0)) for i in full_ids]
    combos = registry.build_combos(registry.factor_winners(recs2), 2)
    rep["planner"] = {"pilot_count": len(set(["A00"] + pil)), "full_after_pilots": full_ids,
                      "combos_from_synthetic_winners": [(c.experiment_id, c.description) for c in combos]}

    # 6) Dışa / içe aktarma + CPU adaptörü
    exp = importer.export_results(out, WORK / "g37_sonuclar.zip", include_weights=["A00-SMOKE"], extra={"profile": "SMOKE"})
    root = importer.safe_extract(Path(exp["zip"]), WORK / "ice_aktarma")
    importer.verify_manifest(root)
    fr = importer.local_frames()
    m = json.loads((root / "runs" / "A00-SMOKE" / "metrics.json").read_text(encoding="utf-8"))
    from sentimenttr.lab import metrics as M

    recomputed = M.classification_report(fr["val"]["label_id"].to_numpy(),
                                         M.to_proba(np.load(root / "runs" / "A00-SMOKE" / "logp3_val.npy")))["macro_f1"]
    adapter = importer.LabSentimentModel(root / "runs" / "A00-SMOKE")
    proba = adapter.predict_proba(["Ürün çok güzel, teşekkürler!", "Berbat, iade ettim."])
    rep["export_import"] = {"zip_mb": exp["mb"], "files": exp["files"], "sha_verified": True,
                            "local_recompute_matches": abs(recomputed - m["metrics"]["validation"]["macro_f1"]) < 1e-6,
                            "adapter_rows_sum_to_one": bool(np.allclose(proba.sum(1), 1)),
                            "adapter_cpu_latency_ms_tiny_model": adapter.cpu_latency_ms(10),
                            "zip_contains_text": False}
    imp = importer.import_results(Path(exp["zip"]), WORK / "ice_aktarma_tam", reps=200, include_smoke=True,
                                  report_path=WORK / "ice_aktarma_raporu.json")
    rep["export_import"]["import_results"] = {
        "runs_imported": len(imp["runs"]), "all_reproduced": all(r["colab_metrics_reproduced"] for r in imp["runs"].values()),
        "recommendation": imp["recommendation"], "any_eligible": bool(imp["eligible"]),
        "deployment_changed": imp["deployment_changed"]}
    rep["seconds"] = round(time.time() - t_start, 1)
    rep["log_tail"] = logs[-15:]
    (config.METRICS_DIR / "g37_duman_testi.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str),
                                                             encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("code_paths", "resume", "safety", "planner", "export_import", "seconds")},
                     ensure_ascii=False, indent=1, default=str))
    ok = (not rep["code_paths"]["failed"] and rep["resume"]["identical"] and rep["resume"]["interrupted"]
          and all(v is not False for v in rep["safety"].values()) and rep["export_import"]["local_recompute_matches"]
          and rep["export_import"]["import_results"]["all_reproduced"]
          and rep["export_import"]["import_results"]["recommendation"] == "keep_deployed_T02")
    print("DUMAN TESTİ:", "GEÇTİ" if ok else "BAŞARISIZ")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
