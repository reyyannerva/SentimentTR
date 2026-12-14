"""G36 — Colab sonuç paketinin yerel doğrulaması, topluluk (ensemble) adayları ve aday seçimi.

Kullanım (Colab'dan indirilen ZIP'i proje dışında herhangi bir yere koyduktan sonra):

    python -m sentimenttr.research.result_import --zip <indirilen>.zip

Adımlar:
1. ZIP, ``artifacts/models/g35/colab/<zaman>/`` altına açılır (Git dışı); mevcut modellere dokunulmaz.
2. Sonuç manifestindeki her dosyanın SHA-256'sı ve her deneyin ``files.sha256.json`` kaydı doğrulanır.
3. Her deneyde veri parmak izi, ``test_partition_accessed = False`` ve logit boyutları (dev 7.441, validation 15.949)
   denetlenir; validation ve dev metrikleri **yerel etiketlerle yeniden hesaplanır** ve rapordakiyle karşılaştırılır.
4. Tam veriyle eğitilmiş (pilot olmayan) deneyler + dev'de ağırlıkları seçilen topluluklar, önceden kaydedilmiş ölçütlerle
   (``selection``) referansa karşı değerlendirilir. Referans: A01 (yeni koşucu, T02 tarifi); yoksa yerel G092-T02 logitleri.
5. Sonuç ``reports/metrics/g36_colab_sonuclari.json`` dosyasına yazılır. **Dağıtım otomatik değiştirilmez.**

Özgün test bölümü bu modülde hiçbir koşulda okunmaz.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config
from sentimenttr.finetune import EXPECTED_CSV_SHA256, load_export, softmax, three_class_metrics
from sentimenttr.research import selection
from sentimenttr.research.runner import sha256_file

IMPORT_ROOT = config.MODELS_DIR / "g35" / "colab"
OUTPUT_JSON = config.METRICS_DIR / "g36_colab_sonuclari.json"
T02_DIR = config.MODELS_DIR / "g092" / "T02"
SIZES = {"logits_dev.npy": 7441, "logits_val.npy": 15949}
T02_RECIPE_SEED_UPPER = 0.6922   # G21: T02 tarifinin 3 tohumundaki en yüksek validation Macro-F1 (0,6922 / 0,6918 / 0,6838)


class ImportErrorTR(RuntimeError):
    pass


def extract(zip_path: Path, root: Path = IMPORT_ROOT) -> Path:
    target = root / time.strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            dest = (target / member).resolve()
            if not dest.is_relative_to(target.resolve()):
                shutil.rmtree(target)
                raise ImportErrorTR(f"Güvensiz arşiv yolu: {member}")
        archive.extractall(target)
    return target


def verify(results_dir: Path) -> dict[str, Any]:
    """Tüm SHA'ları ve deney bütünlüğünü doğrular; metrikleri yerel etiketlerle yeniden hesaplar."""
    results_dir = Path(results_dir)
    problems: list[str] = []
    manifest_path = results_dir / "results_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel, digest in manifest["files"].items():
            p = results_dir / rel
            if not p.exists() or sha256_file(p) != digest:
                problems.append(f"sonuç manifesti: {rel}")
    else:
        problems.append("results_manifest.json yok")
    _, dev, val, _ = load_export()
    experiments = {}
    for mpath in sorted(results_dir.glob("deneyler/*/metrics.json")):
        exp_dir = mpath.parent
        rec = json.loads(mpath.read_text(encoding="utf-8"))
        eid = rec["experiment_id"]
        issues = []
        files = json.loads((exp_dir / "files.sha256.json").read_text(encoding="utf-8"))
        for rel, digest in files.items():
            p = exp_dir / rel
            if p.exists() and sha256_file(p) != digest:
                issues.append(f"SHA uyuşmuyor: {rel}")
        if rec["data"]["csv_sha256"] != EXPECTED_CSV_SHA256 or rec["data"]["test_partition_accessed"]:
            issues.append("veri parmak izi / test erişimi")
        for name, n in SIZES.items():
            arr = np.load(exp_dir / name)
            if arr.shape != (n, 3) or not np.isfinite(arr).all():
                issues.append(f"{name} boyutu/değeri geçersiz: {arr.shape}")
        if not issues:
            for split, frame, fname in (("validation", val, "logits_val.npy"), ("dev", dev, "logits_dev.npy")):
                recomputed = three_class_metrics(frame["label_id"].to_numpy(), np.load(exp_dir / fname))
                if abs(recomputed["macro_f1"] - rec["metrics"][split]["macro_f1"]) > 1e-6:
                    issues.append(f"{split} Macro-F1 yeniden hesaplamayla uyuşmuyor")
        experiments[eid] = {"dir": exp_dir, "record": rec, "issues": issues}
        problems += [f"{eid}: {i}" for i in issues]
    return {"problems": problems, "ok": not problems, "experiments": experiments}


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    out = {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "balanced_accuracy": metrics["balanced_accuracy"],
           "weighted_f1": metrics["weighted_f1"]}
    for c in selection.CLASS_ORDER:
        out[f"f1_{c}"] = metrics["per_class"][c]["f1"]
    return out


def ensembles(members: dict[str, dict[str, np.ndarray]], y_dev: np.ndarray, max_members: int = 3) -> dict[str, dict[str, np.ndarray]]:
    """Aile H: olasılık ortalaması (eşit) ve dev'de seçilen ağırlıklı ortalama. Validation ağırlık seçiminde kullanılmaz."""
    from sklearn.metrics import f1_score

    out = {}
    ranked = sorted(members, key=lambda k: f1_score(y_dev, members[k]["dev"].argmax(1), average="macro"), reverse=True)
    top = ranked[:max_members]
    if len(top) < 2:
        return out
    avg = lambda key, w: np.log(sum(wi * softmax(members[m][key]) for wi, m in zip(w, top)) + 1e-12)  # noqa: E731
    equal = [1 / len(top)] * len(top)
    out[f"H-ESIT({'+'.join(top)})"] = {"dev": avg("dev", equal), "val": avg("val", equal), "members": top, "weights": equal}
    best_w, best = equal, -1.0
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(top)) if abs(sum(w) - 1) < 1e-9]
    for w in grid:
        score = f1_score(y_dev, avg("dev", w).argmax(1), average="macro")
        if score > best + 1e-9:
            best_w, best = list(w), score
    out[f"H-AGIRLIKLI({'+'.join(top)})"] = {"dev": avg("dev", best_w), "val": avg("val", best_w), "members": top,
                                             "weights": [round(float(x), 2) for x in best_w]}
    return out


def local_verified(out_root: Path) -> dict[str, Any]:
    """Colab içinde (paket verisiyle) ön karşılaştırma için: koşucunun çıktı kökünü ``verify`` biçimine getirir."""
    exps = {}
    for mpath in sorted(Path(out_root).glob("*/metrics.json")):
        rec = json.loads(mpath.read_text(encoding="utf-8"))
        exps[rec["experiment_id"]] = {"dir": mpath.parent, "record": rec, "issues": []}
    return {"experiments": exps, "ok": True, "problems": []}


def compare(verified: dict[str, Any], reps: int = 2000, frames: dict[str, Any] | None = None) -> dict[str, Any]:
    from sentimenttr import calibration as cal

    if frames is None:
        _, dev, val, _ = load_export()
    else:
        dev, val = frames["dev"], frames["val"]
    y_dev, y_val, groups = dev["label_id"].to_numpy(), val["label_id"].to_numpy(), val["group"].to_numpy()
    full = {eid: e for eid, e in verified["experiments"].items() if not e["issues"] and not e["record"]["data"]["pilot_subset"]}
    scores = {eid: {"dev": np.load(e["dir"] / "logits_dev.npy"), "val": np.load(e["dir"] / "logits_val.npy")}
              for eid, e in full.items()}
    reference = next((k for k in scores if k.split("-")[0] == "A01" and "-S" not in k), None)
    if reference is None:
        if not (T02_DIR / "logits_dev.npy").exists():
            return {"recommended": None, "keep_deployed_T02": True,
                    "note": "Referans A01 tam veriyle tamamlanmadı; karşılaştırma yapılamadı (yerelde T02 ile yapılır)."}
        reference = "G092-T02 (yerel)"
        scores[reference] = {"dev": np.load(T02_DIR / "logits_dev.npy"), "val": np.load(T02_DIR / "logits_validation.npy")}
    singles = {k: v for k, v in scores.items() if k != reference}
    ens = ensembles(singles, y_dev)
    all_scores = {**scores, **{k: {"dev": v["dev"], "val": v["val"]} for k, v in ens.items()}}
    candidates = {}
    for k, s in all_scores.items():
        t = cal.fit_temperature(s["dev"], y_dev)
        candidates[k] = {"validation": _summary(three_class_metrics(y_val, s["val"])),
                         "dev": _summary(three_class_metrics(y_dev, s["dev"])),
                         "ece_after_ts": cal.evaluate(softmax(s["val"] / t), y_val)["ece_top_label"],
                         "latency_ms": None, "size_gb": full[k]["record"]["model_size_gb"] if k in full else None}
    preds = {k: s["val"].argmax(1) for k, s in all_scores.items()}
    # Tek tohumlu aday, T02 tarifinin bilinen tohum dağılımının ÜST değerini (0,6922; G21) ve A01'i +0,01 geçmeli.
    upper = max([T02_RECIPE_SEED_UPPER] + [candidates[k]["validation"]["macro_f1"] for k in candidates
                                            if k.split("-")[0] == "A01"] + [candidates[reference]["validation"]["macro_f1"]])
    decision = selection.select(candidates, reference, y_val, groups, preds, reps=reps, reference_upper_macro=upper)
    decision["candidates"] = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                                  if kk != "validation" and kk != "dev"} | {
                                      "validation": {a: round(b, 4) for a, b in v["validation"].items()},
                                      "dev": {a: round(b, 4) for a, b in v["dev"].items()}}
                              for k, v in candidates.items()}
    # Ölçüt 8: birden çok tohumu olan adaylarda tohum ortalaması (CONFIRMATION profili)
    bases: dict[str, list[str]] = {}
    for k in full:
        bases.setdefault(k.split("-S")[0], []).append(k)
    ref_base = reference.split("-S")[0]
    ref_seeds = [candidates[k]["validation"]["macro_f1"] for k in bases.get(ref_base, [reference]) if k in candidates]
    ref_mean = float(np.mean(ref_seeds)) if ref_seeds else candidates[reference]["validation"]["macro_f1"]
    decision["seed_summary"] = {}
    for base, ids in bases.items():
        if len(ids) < 2:
            continue
        vals = np.array([candidates[i]["validation"]["macro_f1"] for i in ids])
        neutral = np.array([candidates[i]["validation"]["f1_Nötr"] for i in ids])
        decision["seed_summary"][base] = {"seeds": sorted(ids), "macro_f1_mean": round(float(vals.mean()), 4),
                                          "macro_f1_std": round(float(vals.std(ddof=1)), 4),
                                          "neutral_f1_mean": round(float(neutral.mean()), 4),
                                          "reference_seed_mean": round(ref_mean, 4),
                                          "seed_mean_ok": bool(base != ref_base and vals.mean() >= ref_mean + selection.CRITERIA["min_macro_gain"])}
    decision["ensembles"] = {k: {"members": v["members"], "weights": v["weights"]} for k, v in ens.items()}
    decision["latency_note"] = ("CPU gecikmesi yalnızca diğer tüm ölçütleri geçen aday için ölçülür "
                                "(scripts/measure_performance.py); ölçülmeden aday uygun sayılmaz.")
    return decision


def run(zip_path: Path | None = None, results_dir: Path | None = None, reps: int = 2000) -> dict[str, Any]:
    if zip_path is not None:
        results_dir = extract(zip_path)
    if results_dir is None:
        raise ValueError("--zip veya --dir verin.")
    verified = verify(results_dir)
    report: dict[str, Any] = {"results_dir": str(Path(results_dir).relative_to(config.PROJECT_ROOT))
                              if Path(results_dir).is_relative_to(config.PROJECT_ROOT) else str(results_dir),
                              "verification_ok": verified["ok"], "problems": verified["problems"],
                              "experiments": {k: {"pilot": e["record"]["data"]["pilot_subset"], "issues": e["issues"],
                                                  "dev_macro_f1": round(e["record"]["metrics"]["dev"]["macro_f1"], 4),
                                                  "validation_macro_f1": round(e["record"]["metrics"]["validation"]["macro_f1"], 4)}
                                              for k, e in verified["experiments"].items()},
                              "evaluation_label": "geliştirme sonucu; özgün test kullanılmadı",
                              "deployment_changed": False}
    if verified["experiments"]:
        report["selection"] = compare(verified, reps=reps)
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab sonuçlarını doğrula ve karşılaştır (dağıtımı değiştirmez).")
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--dir", type=Path)
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args(argv)
    report = run(args.zip, args.dir, args.reps)
    print("Doğrulama:", "GEÇTİ" if report["verification_ok"] else report["problems"][:10])
    sel = report.get("selection")
    if sel:
        print("Önerilen aday:", sel["recommended"] or "yok — G092-T02 korunur")
        for k, reasons in sel["rejected"].items():
            print(f"  reddedildi {k}: {reasons}")
    print(f"Yazıldı: {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
