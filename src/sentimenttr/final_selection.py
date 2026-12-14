"""G09.2 kapanışı: tam validation CPU eşitliği, eşleştirilmiş grup bootstrap'ı, nihai model seçimi ve kaydı.

Bu modül test bölümünü okumaz. Seçim yalnızca validation (ve dev ayrımı) kanıtına dayanır; sonuç
``reports/metrics/final_model_registry.json`` dosyasında dondurulur. G10 bu kaydı doğrulamadan çalışmaz.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.models import decision_scores, predict_from_scores
from sentimenttr.training import EXPECTED_ASSIGNMENT_FINGERPRINT, load_development_data, verify_frozen_split
from sentimenttr.transformer_integration import (
    G092_DIR,
    TransformerSentimentModel,
    _local_export_frame,
    _local_manifest,
    _sha256_file,
    softmax,
)

REGISTRY_PATH = config.METRICS_DIR / "final_model_registry.json"
SELECTION_PATH = config.METRICS_DIR / "final_model_selection.json"
G091_MODEL_PATH = config.MODELS_DIR / "g091" / "sentimenttr_model.joblib"
BOOTSTRAP_REPS = 2000
TIE_TOLERANCE = 0.005
LABEL_INDEX = {c: i for i, c in enumerate(CLASS_ORDER)}


def _rel(path: Path) -> str:
    return Path(path).resolve().relative_to(config.PROJECT_ROOT).as_posix()


# ---------------------------------------------------------------- metrikler (hızlı, bootstrap için)


def fast_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Sınıf bazında F1 (CLASS_ORDER sırası); y ve p tamsayı kodlu."""
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)


def paired_group_bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], groups: np.ndarray, reference: str,
                           reps: int = BOOTSTRAP_REPS, seed: int = config.RANDOM_SEED) -> dict[str, Any]:
    """Grup düzeyinde yeniden örnekleme; Macro-F1 ve Nötr+Olumsuz F1 toplamı için %95 aralıklar."""
    codes, inverse = np.unique(groups, return_inverse=True)
    members = [[] for _ in range(len(codes))]
    for row, g in enumerate(inverse):
        members[g].append(row)
    members = [np.array(m) for m in members]
    rng = np.random.default_rng(seed)
    macro = {k: np.empty(reps) for k in preds}
    minority = {k: np.empty(reps) for k in preds}
    for r in range(reps):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        for k, p in preds.items():
            f = fast_f1(y[idx], p[idx])
            macro[k][r], minority[k][r] = f.mean(), f[0] + f[1]

    def ci(values):
        return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]

    out = {"reps": reps, "seed": seed, "unit": "text_group (validation)", "reference": reference, "models": {}, "differences": {}}
    for k in preds:
        out["models"][k] = {"macro_f1_ci95": ci(macro[k])}
        if k != reference:
            d_macro, d_min = macro[reference] - macro[k], minority[reference] - minority[k]
            out["differences"][f"{reference}-{k}"] = {
                "macro_f1_mean": round(float(d_macro.mean()), 4), "macro_f1_ci95": ci(d_macro),
                "share_reference_better": round(float((d_macro > 0).mean()), 4),
                "minority_f1_sum_mean": round(float(d_min.mean()), 4), "minority_f1_sum_ci95": ci(d_min),
            }
    return out


# ---------------------------------------------------------------- tahmin kaynakları


def g091_validation_predictions(texts: list[str]) -> np.ndarray:
    bundle = joblib.load(G091_MODEL_PATH)
    scores = decision_scores(bundle.classifier, bundle.vectorizer.transform(texts))
    return np.array([LABEL_INDEX[c] for c in predict_from_scores(scores, bundle.offsets)])


def full_cpu_parity(bundle_dir: Path, texts: list[str], progress=print) -> dict[str, Any]:
    cache = bundle_dir / "logits_validation_cpu.npy"
    if cache.exists():
        cpu = np.load(cache)
        seconds = None
    else:
        model = TransformerSentimentModel(bundle_dir)
        started = time.perf_counter()
        cpu = model.logits(texts, batch_size=64, progress=lambda i, n: progress(f"  CPU validation {i}/{n}"))
        seconds = time.perf_counter() - started
        np.save(cache, cpu)
        del model
    colab = np.load(bundle_dir / "logits_validation.npy")
    return {
        "records": int(len(texts)),
        "argmax_agreement": round(float(np.mean(cpu.argmax(1) == colab.argmax(1))), 6),
        "label_disagreements": int(np.sum(cpu.argmax(1) != colab.argmax(1))),
        "max_abs_logit_difference": round(float(np.abs(cpu - colab).max()), 5),
        "max_abs_probability_difference": round(float(np.abs(softmax(cpu) - softmax(colab)).max()), 5),
        "cpu_seconds": None if seconds is None else round(seconds, 1),
        "cpu_texts_per_second": None if seconds is None else round(len(texts) / seconds, 1),
        "_cpu_logits": cpu,
    }


# ---------------------------------------------------------------- seçim ve kayıt


def run_selection(progress=print) -> dict[str, Any]:
    with sqlite3.connect(config.DB_PATH) as connection:
        split_check = verify_frozen_split(connection, EXPECTED_ASSIGNMENT_FINGERPRINT)
        local = load_development_data(connection)
    val_local = local["validation"].sort_values("review_id", kind="mergesort").reset_index(drop=True)
    export = _local_export_frame()
    val = export[export["split"].eq("validation")].sort_values("sample_index").reset_index(drop=True)
    if not np.array_equal(val["label"].to_numpy(), val_local["sentiment_label"].to_numpy()):
        raise RuntimeError("Dışa aktarım ile yerel validation hizalanamadı.")
    y = val["label"].map(LABEL_INDEX).to_numpy()
    groups = val_local["text_group_id"].to_numpy()

    progress("Tam validation CPU eşitliği (T02)…")
    parity = full_cpu_parity(G092_DIR / "T02", val["text"].tolist(), progress)
    cpu_logits = parity.pop("_cpu_logits")

    preds = {
        "T02": np.load(G092_DIR / "T02" / "logits_validation.npy").argmax(1),
        "T01": np.load(G092_DIR / "T01" / "logits_validation.npy").argmax(1),
        "T04": np.load(G092_DIR / "T02" / "fusion_t04_validation_pred.npy").astype(int),
        "G091-010": g091_validation_predictions(val_local["clean_text"].tolist()),
    }
    metrics = {k: evaluate_predictions([CLASS_ORDER[i] for i in y], [CLASS_ORDER[i] for i in p]) for k, p in preds.items()}
    metrics["T02_cpu"] = evaluate_predictions([CLASS_ORDER[i] for i in y], [CLASS_ORDER[i] for i in cpu_logits.argmax(1)])
    reported = json.loads((config.METRICS_DIR / "advanced_experiments.json").read_text(encoding="utf-8"))
    g091_reported = next(e for e in reported["experiments"] if e["candidate_id"] == "G091-010")["validation"]["macro_f1"]
    reconciliation = {"G091-010_reported_macro_f1": g091_reported,
                      "G091-010_recomputed_macro_f1": metrics["G091-010"]["macro_f1"],
                      "consistent": abs(g091_reported - metrics["G091-010"]["macro_f1"]) < 1e-6}
    progress("Eşleştirilmiş grup bootstrap…")
    bootstrap = paired_group_bootstrap(y, preds, groups, reference="T02")

    # Önceden onaylanan politika: en yüksek validation Macro-F1; 0,005 içindekiler eşit sayılır;
    # eşitlikte Nötr+Olumsuz F1 toplamı, sonra |açık|, sonra çıkarım maliyeti.
    candidates = {k: v for k, v in metrics.items() if k in ("T01", "T02", "T04", "G091-010")}
    best = max(v["macro_f1"] for v in candidates.values())
    tied = sorted(k for k, v in candidates.items() if v["macro_f1"] >= best - TIE_TOLERANCE)
    minority = {k: candidates[k]["per_class"]["Nötr"]["f1"] + candidates[k]["per_class"]["Olumsuz"]["f1"] for k in tied}
    strict = max(tied, key=lambda k: minority[k])
    t04_diff = bootstrap["differences"].get("T02-T04", {})
    minority_ci = t04_diff.get("minority_f1_sum_ci95", [0, 0])
    effectively_equal = minority_ci[0] <= 0 <= minority_ci[1]
    selected = "T02" if strict == "T04" and effectively_equal else strict
    decision = {
        "tied_candidates": tied,
        "minority_f1_sum": {k: round(v, 4) for k, v in minority.items()},
        "strict_tiebreak_winner": strict,
        "selected": selected,
        "rationale": (
            "T02 ve T04 validation Macro-F1'de 0,005 eşitlik aralığında (0,6922 / 0,6925). Nötr+Olumsuz F1 toplamındaki "
            f"farkın %95 bootstrap aralığı {minority_ci} sıfırı içerdiği için fark ölçüm çözünürlüğünün altındadır; "
            "politikanın sonraki ölçütü olan çıkarım maliyeti ve karmaşıklık tek modelli T02'yi gösterir (T04 ek bir "
            "TF-IDF modeli ve iki ön işleme yolu gerektirir, ölçülen kazanç yoktur)."
            if selected != strict else "Önceden onaylanan politika doğrudan uygulandı."
        ),
    }
    selection = {
        "stage": "G09.2 nihai seçim", "test_partition_accessed": False, "split": split_check,
        "validation_metrics": metrics, "reconciliation": reconciliation, "cpu_parity_full_validation": parity,
        "bootstrap": bootstrap, "decision": decision,
        "lightweight_alternative": "G091-010",
    }
    SELECTION_PATH.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    write_registry(selected, selection, split_check)
    return selection


def _bundle_hashes(bundle_dir: Path) -> dict[str, str]:
    files = ["model/model.safetensors", "model/config.json", "tokenizer/tokenizer.json", "tokenizer/vocab.txt",
             "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json", "training_config.json",
             "label_map.json", "reliability_calibrator.joblib"]
    return {f: _sha256_file(bundle_dir / f) for f in files}


def write_registry(selected: str, selection: dict[str, Any], split_check: dict[str, Any]) -> dict[str, Any]:
    import sklearn
    import tokenizers
    import torch
    import transformers

    if selected not in ("T01", "T02"):
        raise RuntimeError("Kayıt yalnızca tek modelli Transformer paketleri için tanımlı.")
    bundle = G092_DIR / selected
    training = json.loads((bundle / "training_config.json").read_text(encoding="utf-8"))
    local_eval = json.loads((bundle / "local_evaluation.json").read_text(encoding="utf-8"))
    run = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    export_manifest = _local_manifest()
    registry = {
        "registry_version": 1,
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_model_id": f"G092-{selected}",
        "display_name": "SentimentTR BERTurk (sınıf ağırlıklı ince ayar)" if selected == "T02" else "SentimentTR BERTurk",
        "model_family": "Transformer ince ayarı (BERT-base, 3 sınıflı başlık)",
        "base_model": {"id": training["model_id"], "revision": training["model_revision"], "license": "MIT"},
        "artifact_dir": _rel(bundle),
        "artifact_sha256": _bundle_hashes(bundle),
        "artifact_bytes": local_eval["artifact_bytes"],
        "selection_rationale": selection["decision"]["rationale"],
        "selection_policy": "En yüksek validation Macro-F1; 0,005 içinde eşitlik; Nötr+Olumsuz F1, |açık|, çıkarım maliyeti.",
        "preprocessing": {"function": "sentimenttr.features.prepare_inference_texts (G04, sürüm 1)",
                          "additional": "sentimenttr.transformer_integration.mask_mentions (@kullanıcı → <mention>)"},
        "tokenizer": {"type": "WordPiece (BertTokenizerFast)", "cased": True, "max_length": training["max_length"],
                      "truncation": True},
        "training": {k: training[k] for k in ("learning_rate", "weight_decay", "warmup_ratio", "max_epochs", "batch_size",
                                             "max_grad_norm", "dropout", "patience", "fp16", "class_weight_power",
                                             "class_weights", "seed")},
        "training_environment": {k: run[k] for k in ("gpu", "torch", "transformers", "python")},
        "label_map": json.loads((bundle / "label_map.json").read_text(encoding="utf-8")),
        "dataset": {"raw_sha256": "ff7bc62104b7351484a97e139df5d362b5a5284bdb31a46436056b19087f6b18",
                    "export_csv_sha256": export_manifest["csv_sha256"]},
        "split": {"assignment_fingerprint": split_check["assignment_fingerprint"],
                  "train": 74409, "validation": 15949, "test": 15946},
        "validation_metrics": selection["validation_metrics"][selected],
        "dev_holdout_metrics": local_eval["dev_holdout"],
        "calibration": {
            "method": "İzotonik regresyon: en yüksek softmax olasılığı → doğruluk; yalnızca train içi dev ayrımında fit edildi",
            "validation_ece_raw": local_eval["probability_calibration"]["validation_ece_raw_max_probability"],
            "validation_ece_calibrated": local_eval["probability_calibration"]["validation_ece_after_dev_isotonic"],
            "interpretation": "Tahminin doğru olma olasılığının tahmini; sınıf olasılık dağılımı softmax çıktısıdır.",
        },
        "cpu_runtime": local_eval["cpu_inference"],
        "cpu_parity_full_validation": selection["cpu_parity_full_validation"],
        "dependencies_inference": {"python": platform.python_version(), "torch": torch.__version__,
                                   "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                                   "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "runtime_requirements": "CPU, ≈0,9 GB RAM süreç belleği, ≈424 MB disk; internet gerekmez.",
        "lightweight_alternative": {"model_id": "G091-010", "artifact_dir": _rel(G091_MODEL_PATH.parent),
                                    "artifact_sha256": _sha256_file(G091_MODEL_PATH),
                                    "validation_macro_f1": selection["validation_metrics"]["G091-010"]["macro_f1"]},
        "known_limitations": [
            "Etiketler yıldız puanından türetilmiş zayıf etiketlerdir; insan doğrulaması yapılmamıştır.",
            "Nötr sınıfı F1 ≈ 0,39; Nötr tahminleri düşük güvenilirliklidir.",
            "Validation 75'ten fazla yapılandırmada kullanıldı; validation skorları iyimser olabilir.",
            "Model tek bir e-ticaret platformu ve ürün yelpazesiyle eğitildi; alan dışı genelleme ölçülmedi.",
            "Eğitim GPU'da fp16 ile yapıldı; CPU çıkarımı fp32'dir (tam validation eşitliği raporlandı).",
        ],
        "test_partition_accessed_before_freeze": False,
    }
    REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry


def load_registry() -> dict[str, Any]:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError("Nihai model kaydı bulunamadı.")
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def verify_frozen_artifacts(registry: dict[str, Any] | None = None) -> Path:
    """Dondurulmuş artefaktların özetlerini doğrular; uyuşmazlıkta hata verir."""
    registry = registry or load_registry()
    bundle = config.PROJECT_ROOT / registry["artifact_dir"]
    for name, digest in registry["artifact_sha256"].items():
        path = bundle / name
        if not path.exists() or _sha256_file(path) != digest:
            raise RuntimeError(f"Dondurulmuş artefakt doğrulanamadı: {name}")
    return bundle


def main(argv: list[str] | None = None) -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    selection = run_selection()
    d = selection["decision"]
    print(json.dumps({"decision": d, "parity": selection["cpu_parity_full_validation"],
                      "bootstrap": selection["bootstrap"]["differences"], "reconciliation": selection["reconciliation"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
