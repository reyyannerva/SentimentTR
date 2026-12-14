"""G57 sonuçlarının (ara paket veya son paket) yerelde güvenli içe aktarımı.

1. Yol geçişi korumalı çıkarma (``..``, mutlak yol reddedilir).
2. ``results_manifest.json`` SHA-256 doğrulaması; manifest test erişimi bildirirse içe aktarma durur.
3. Her koşunun dev/val log-olasılıkları **yerel etiketlerle** yeniden değerlendirilir (Colab'daki sayılara güvenilmez);
   Colab'ın bildirdiği Macro-F1 ile fark > 0,001 ise uyarı verilir.
4. Dağıtımdaki T02'nin yerel logitleriyle aynı karar prosedürü (dev'de uydurulan ofset) altında eşleştirilmiş grup
   bootstrap + Holm. Dağıtımdaki model, uygulama ve test artefaktları değiştirilmez; test bölümüne erişilmez.

Kullanım: ``python -m sentimenttr.transfer.importer --zip g57_sonuclar_*.zip [--zip g57_ara_*.zip ...]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config
from sentimenttr.transfer import evaluation
from sentimenttr.transfer.data import dev_folds

TARGET = config.PROJECT_ROOT / "reports" / "g57_sonuclar"
REPORT = config.METRICS_DIR / "g57_ice_aktarma.json"
T02_DIR = config.MODELS_DIR / "g092" / "T02"


def local_frames():
    from sentimenttr.lab.importer import local_frames as lf

    return lf()


def t02_logp() -> tuple[np.ndarray, np.ndarray]:
    def lsm(x):
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    return lsm(np.load(T02_DIR / "logits_dev.npy")), lsm(np.load(T02_DIR / "logits_validation.npy"))


def import_zips(zips: list[Path], target_root: Path = TARGET, reps: int = 2000, frames=None,
                t02: tuple[np.ndarray, np.ndarray] | None = None, report_path: Path | None = REPORT) -> dict[str, Any]:
    from sentimenttr.lab.importer import safe_extract, verify_manifest

    frames = frames or local_frames()
    y_dev, y_val = frames["dev"]["label_id"].to_numpy(), frames["val"]["label_id"].to_numpy()
    folds = dev_folds(frames["dev"]["group"].to_numpy())
    t02_dev, t02_val = t02 or t02_logp()
    ref = evaluation.evaluate_model(t02_dev, y_dev, folds, t02_val, y_val)
    t02_pred = evaluation.decision.apply_offsets(evaluation.proba(t02_val), np.array(ref["offsets"]))
    runs: dict[str, Any] = {}
    sources = {}
    for zp in zips:
        zp = Path(zp)
        dest = safe_extract(zp, Path(target_root) / zp.stem)
        man = verify_manifest(dest)
        sources[zp.name] = {"sha256_verified": True, "kind": man.get("kind"), "files": len(man["files"])}
        for d in sorted((dest / "runs").glob("*")) if (dest / "runs").exists() else []:
            if not (d / "logp_dev.npy").exists():
                continue
            ld, lv = np.load(d / "logp_dev.npy"), np.load(d / "logp_val.npy")
            if len(ld) != len(y_dev) or len(lv) != len(y_val):
                raise ValueError(f"{d.name}: log-olasılık boyutu yerel dev/val ile uyuşmuyor")
            ev = evaluation.evaluate_model(ld, y_dev, folds, lv, y_val)
            reported = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
            rep_f1 = reported.get("evaluation", {}).get("val_raw", {}).get("macro_f1")
            mismatch = rep_f1 is not None and abs(rep_f1 - ev["val_raw"]["macro_f1"]) > 1e-3
            runs[d.name] = {"source": zp.name, "eval": {k: v for k, v in ev.items() if not k.endswith("_full")},
                            "val_confusion_offset": ev["val_offset_full"]["confusion_matrix"],
                            "colab_reported_val_macro_f1": rep_f1, "recompute_mismatch": mismatch,
                            "train_min": reported.get("train_min"), "params": reported.get("params"),
                            "updates_skipped": reported.get("updates_skipped"),
                            "_pred": evaluation.decision.apply_offsets(evaluation.proba(lv), np.array(ev["offsets"]))}
    boots = evaluation.compare_to_reference(y_val, frames["val"]["group"].to_numpy(),
                                            {k: v["_pred"] for k, v in runs.items()}, t02_pred, reps=reps) if runs else {}
    for k, v in runs.items():
        v.pop("_pred")
        v["vs_t02_val_offset"] = boots[k]
        v["promotion"] = evaluation.promotion(v["eval"]["val_offset"], ref["val_offset"], boots[k],
                                              v["eval"]["dev_crossfit"]["macro_f1"], ref["dev_crossfit"]["macro_f1"])
    out = {"sources": sources, "t02_local": {k: v for k, v in ref.items() if not k.endswith("_full")}, "runs": runs,
           "promotion_rule": evaluation.PROMOTION, "deployment_changed": False, "test_partition_accessed": False}
    if report_path is not None:
        Path(report_path).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G57 Colab sonuçlarını doğrula ve yerelde yeniden değerlendir.")
    ap.add_argument("--zip", action="append", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)
    out = import_zips([Path(z) for z in a.zip], reps=a.reps)
    for k, v in out["runs"].items():
        e = v["eval"]
        print(f"{k}: val dev-ofsetli Macro-F1 {e['val_offset']['macro_f1']} (Nötr {e['val_offset']['f1_Nötr']}) | "
              f"T02'ye fark {v['vs_t02_val_offset']['diff']:+.4f} GA {np.round(v['vs_t02_val_offset']['ci95'], 4).tolist()} "
              f"| p_holm {v['vs_t02_val_offset']['p_holm']:.3f} | terfi {v['promotion']['eligible']}"
              f"{' | UYARI: Colab metriğiyle uyuşmuyor' if v['recompute_mismatch'] else ''}")
    print(f"Rapor: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
