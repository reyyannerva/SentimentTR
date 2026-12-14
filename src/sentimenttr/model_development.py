"""G20–G22 — Geliştirme kümesi analizi: tohum kararlılığı, topluluk, sonradan logit ofseti, terfi kararı, 5 yıldız.

Yalnızca dev ayrımı (seçim/ayar) ve validation (karşılaştırma) kullanılır; test hiçbir koşulda okunmaz.
Protokol: docs/g17_deney_protokolu.md. Çıktı: reports/metrics/g21_model_gelistirme.json
"""

from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.finetune import CLASS_ORDER, OUTPUT_ROOT, load_export, softmax, star_metrics, three_class_metrics
from sentimenttr.label_quality import near_duplicate_key

T02_DIR = config.MODELS_DIR / "g092" / "T02"
OUTPUT_JSON = config.METRICS_DIR / "g21_model_gelistirme.json"
RECIPE_RUNS = {"T02 (tohum 42, GPU fp16)": T02_DIR, "G21-R43 (tohum 43, CPU)": OUTPUT_ROOT / "G21-R43",
               "G21-R44 (tohum 44, CPU)": OUTPUT_ROOT / "G21-R44"}
VARIANT_RUNS = {"G21-MT (çok görevli, tohum 42, CPU)": OUTPUT_ROOT / "G21-MT",
                "G21-LS (label smoothing)": OUTPUT_ROOT / "G21-LS", "G21-LA (logit ayarlı kayıp)": OUTPUT_ROOT / "G21-LA"}
BOOTSTRAP_REPS = 2000
PROMOTION = {"min_macro_gain": 0.01, "max_class_f1_drop": 0.01}


def _logits(run_dir: Path, part: str) -> np.ndarray | None:
    name = {"dev": "logits_dev.npy", "val": "logits_validation.npy" if run_dir == T02_DIR else "logits_val.npy"}[part]
    path = run_dir / name
    return np.load(path) if path.exists() else None


def paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, groups: np.ndarray,
                     reps: int = BOOTSTRAP_REPS, seed: int = config.RANDOM_SEED) -> dict[str, Any]:
    from sentimenttr.final_selection import fast_f1

    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(inverse.max() + 2))
    members = [order[bounds[g]:bounds[g + 1]] for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    d_macro, d_cls = np.empty(reps), np.empty((reps, 3))
    for r in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        fa, fb = fast_f1(y[idx], pa[idx]), fast_f1(y[idx], pb[idx])
        d_macro[r], d_cls[r] = fa.mean() - fb.mean(), fa - fb
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
    return {"macro_f1_diff_mean": round(float(d_macro.mean()), 4), "macro_f1_diff_ci95": ci(d_macro),
            "class_f1_diff_ci95": {c: ci(d_cls[:, i]) for i, c in enumerate(CLASS_ORDER)},
            "share_candidate_better": round(float((d_macro > 0).mean()), 4)}


def select_offsets(logits_dev: np.ndarray, y_dev: np.ndarray, grid: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Sonradan sınıf ofseti (Olumlu = 0 sabit); yalnızca dev Macro-F1'i ile ızgarada seçilir."""
    from sklearn.metrics import f1_score

    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2) if grid is None else grid
    best, best_score = np.zeros(3), -1.0
    for b0, b1 in product(grid, grid):
        offset = np.array([b0, b1, 0.0])
        score = f1_score(y_dev, (logits_dev + offset).argmax(1), average="macro")
        if score > best_score + 1e-9:
            best, best_score = offset, score
    return best, float(best_score)


def _summary(metrics: dict) -> dict[str, Any]:
    return {"accuracy": round(metrics["accuracy"], 4), "macro_f1": round(metrics["macro_f1"], 4),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 4), "weighted_f1": round(metrics["weighted_f1"], 4),
            "log_loss": round(metrics["log_loss"], 4),
            **{f"f1_{c}": round(metrics["per_class"][c]["f1"], 4) for c in CLASS_ORDER},
            **{f"precision_{c}": round(metrics["per_class"][c]["precision"], 4) for c in CLASS_ORDER},
            **{f"recall_{c}": round(metrics["per_class"][c]["recall"], 4) for c in CLASS_ORDER},
            "min_class_f1": round(min(metrics["per_class"][c]["f1"] for c in CLASS_ORDER), 4)}


def promotion_decision(candidate: dict, reference_mean: dict, reference_upper: dict, bootstrap: dict, single_seed: bool) -> dict:
    target = (reference_upper if single_seed else reference_mean)["macro_f1"] + PROMOTION["min_macro_gain"]
    drops = {c: round(reference_mean[f"f1_{c}"] - candidate[f"f1_{c}"], 4) for c in CLASS_ORDER}
    checks = {
        "macro_f1_threshold": round(target, 4),
        "macro_f1_ok": candidate["macro_f1"] >= target,
        "class_f1_drops": drops,
        "class_f1_ok": all(d <= PROMOTION["max_class_f1_drop"] for d in drops.values()),
        "balanced_accuracy_ok": candidate["balanced_accuracy"] >= reference_mean["balanced_accuracy"],
        "bootstrap_ci_excludes_zero": bootstrap["macro_f1_diff_ci95"][0] > 0,
    }
    checks["promote"] = all(v for k, v in checks.items() if k.endswith("_ok") or k == "bootstrap_ci_excludes_zero")
    return checks


def classical_star_baselines(fit: pd.DataFrame, val: pd.DataFrame) -> dict[str, Any]:
    """Anlamlı 5 yıldız tabanları: kelime TF-IDF + dengeli çok sınıflı LR ve Ridge regresyonu (fit → validation)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200_000)
    x_fit = vectorizer.fit_transform(fit["text"])
    x_val = vectorizer.transform(val["text"])
    y_fit, y_val = fit["rating"].to_numpy(), val["rating"].to_numpy()
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0)
    lr.fit(x_fit, y_fit)
    out = {"baseline_tfidf_lr_balanced_5class": star_metrics(y_val, lr.predict_proba(x_val))}
    ridge = Ridge(alpha=1.0).fit(x_fit, y_fit.astype(float))
    continuous = np.clip(ridge.predict(x_val), 1, 5)
    onehot = np.eye(5)[np.rint(continuous).astype(int) - 1]
    metrics = star_metrics(y_val, onehot)
    metrics["mae_expected"] = float(np.abs(continuous - y_val).mean())
    metrics["note"] = "Regresyon: en olası yıldız = yuvarlanmış tahmin; mae_expected = sürekli tahminin MAE'si."
    out["baseline_tfidf_ridge_regression"] = metrics
    return out


def run(progress=print) -> dict[str, Any]:
    fit, dev, val, _ = load_export()
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    groups = val["group"].to_numpy()
    report: dict[str, Any] = {"stage": "G20–G22 geliştirme analizi (yalnızca dev + validation)",
                              "evaluation_split": "validation (15.949; G09'dan beri tekrar kullanılan geliştirme kümesi)",
                              "test_partition_accessed": False, "generated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    # 1) T02 tarifi: tohum kararlılığı
    recipe = {}
    for name, path in RECIPE_RUNS.items():
        lv = _logits(path, "val")
        if lv is not None:
            recipe[name] = {"val": lv, "dev": _logits(path, "dev")}
    rows = {name: _summary(three_class_metrics(y_val, r["val"])) for name, r in recipe.items()}
    frame = pd.DataFrame(rows).T
    report["recipe_seeds"] = {"runs": rows, "n_seeds": len(rows),
                              "mean": frame.mean().round(4).to_dict(), "std": frame.std(ddof=1).round(4).to_dict() if len(rows) > 1 else None,
                              "min": frame.min().round(4).to_dict(), "max": frame.max().round(4).to_dict()}
    histories = {}
    for name, path in RECIPE_RUNS.items():
        curve = path / "learning_curves.csv"
        if curve.exists():
            h = pd.read_csv(curve)
            histories[name] = {"best_epoch": float(h.loc[h["dev_macro_f1"].idxmax(), "epoch"]),
                               "dev_loss_min_epoch": float(h.loc[h["dev_loss"].idxmin(), "epoch"]),
                               "dev_f1_notr_range": [round(float(h["dev_f1_Nötr"].min()), 4), round(float(h["dev_f1_Nötr"].max()), 4)],
                               "final_train_monitor_macro_f1": round(float(h["train_monitor_macro_f1"].iloc[-1]), 4),
                               "final_dev_macro_f1": round(float(h["dev_macro_f1"].iloc[-1]), 4)}
    report["recipe_learning_behaviour"] = histories
    reference_mean = report["recipe_seeds"]["mean"]
    reference_upper = report["recipe_seeds"]["max"]
    t02_val_pred = recipe[next(iter(recipe))]["val"].argmax(1)

    candidates = {}
    # 2) Tohum topluluğu (yalnızca ≥2 tohum varsa)
    if len(recipe) >= 2:
        probs = np.mean([softmax(r["val"]) for r in recipe.values()], axis=0)
        candidates[f"G21-ENS ({len(recipe)} tohum olasılık ortalaması)"] = {"val_logits": np.log(probs), "single_seed": False}
    # 3) Sonradan logit ofseti (T02, dev'de seçilir)
    t02 = recipe[next(iter(recipe))]
    offset, dev_score = select_offsets(t02["dev"], y_dev)
    candidates["G21-PH (T02 + dev'de seçilen sınıf ofseti)"] = {"val_logits": t02["val"] + offset, "single_seed": True,
                                                                "extra": {"offset": offset.round(2).tolist(), "dev_macro_f1": round(dev_score, 4)}}
    # 4) Varyant koşuları
    for name, path in VARIANT_RUNS.items():
        lv = _logits(path, "val")
        if lv is not None:
            candidates[name] = {"val_logits": lv, "single_seed": True}
    report["candidates"] = {}
    for name, c in candidates.items():
        summary = _summary(three_class_metrics(y_val, c["val_logits"]))
        boot = paired_bootstrap(y_val, c["val_logits"].argmax(1), t02_val_pred, groups)
        report["candidates"][name] = {"validation": summary, "bootstrap_vs_T02_seed42": boot,
                                      "promotion": promotion_decision(summary, reference_mean, reference_upper, boot, c["single_seed"]),
                                      **c.get("extra", {})}
    promoted = [n for n, c in report["candidates"].items() if c["promotion"]["promote"]]
    report["decision"] = {"promoted": promoted,
                          "action": "T02 korunur" if not promoted else f"Terfi adayı: {promoted}",
                          "rule": "docs/g17_deney_protokolu.md §5"}
    # 5) Yakın tekrar alt grubu (validation; T02)
    keys = val["text"].map(near_duplicate_key)
    other = set(fit["text"].map(near_duplicate_key)) | set(dev["text"].map(near_duplicate_key))
    mask = keys.isin(other).to_numpy()
    report["near_duplicate_subgroup_T02"] = {
        "validation_records_with_train_near_duplicate": int(mask.sum()), "share": round(float(mask.mean()), 4),
        "with_near_duplicate": _summary(three_class_metrics(y_val[mask], t02["val"][mask])),
        "without_near_duplicate": _summary(three_class_metrics(y_val[~mask], t02["val"][~mask])),
    }
    # 6) 5 yıldız (çok görevli başlık) + taban modeller
    mt = OUTPUT_ROOT / "G21-MT" / "logits5_val.npy"
    stars_val = val["rating"].to_numpy()
    prior = np.bincount(fit["rating"].to_numpy() - 1, minlength=5) / len(fit)
    stars = {"baseline_always_5": star_metrics(stars_val, np.tile(np.eye(5)[4], (len(val), 1))),
             "baseline_train_prior": star_metrics(stars_val, np.tile(prior, (len(val), 1))),
             **classical_star_baselines(fit, val)}
    if mt.exists():
        p5 = softmax(np.load(mt))
        stars["G21-MT"] = star_metrics(stars_val, p5)
        three_from_mt = np.load(OUTPUT_ROOT / "G21-MT" / "logits_val.npy").argmax(1)
        grouped = np.column_stack([p5[:, 0] + p5[:, 1], p5[:, 2], p5[:, 3] + p5[:, 4]]).argmax(1)
        stars["G21-MT"]["head_consistency_3class_vs_grouped_stars"] = round(float((three_from_mt == grouped).mean()), 4)
    report["five_star"] = stars
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    r = run()
    print(json.dumps({"seeds": r["recipe_seeds"]["runs"], "decision": r["decision"]}, ensure_ascii=False, indent=1))
    for n, c in r["candidates"].items():
        print(n, c["validation"]["macro_f1"], c["bootstrap_vs_T02_seed42"]["macro_f1_diff_ci95"], c["promotion"]["promote"], c.get("offset"))
    print(json.dumps(r["near_duplicate_subgroup_T02"], ensure_ascii=False)[:600])
    print({k: (v["qwk"], v["macro_f1"]) for k, v in r["five_star"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
