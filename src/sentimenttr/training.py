"""G08: çoğunluk tabanı ve altı zorunlu TF-IDF deneyi (yalnızca train/validation).

Test bölümünün metinleri bu modülde hiçbir zaman okunmaz. Dondurulmuş bölme,
G06 atama fingerprint'i ile doğrulanır.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.features import fit_representation, prepare_inference_texts
from sentimenttr.splitting import _fingerprint, require_complete_splits

EXPECTED_ASSIGNMENT_FINGERPRINT = "4aa0b26ace49a6302b1837cd9b7bd46579a6a6fc4d61797593b238081a7f7aaa"
DEVELOPMENT_PARTITIONS = ("train", "validation")
ARTIFACT_SUBDIR = "g08"
LOGREG_MAX_ITER = 1000
LOGREG_RETRY_MAX_ITER = 4000
THREAD_LIMIT = 8

# experiment_id -> (temsil, sınıflandırıcı türü, açıklama)
EXPERIMENTS: dict[str, tuple[str | None, str, str]] = {
    "E00": (None, "majority", "Çoğunluk sınıfı tabanı"),
    "E01": ("word", "logreg", "Kelime TF-IDF + Lojistik Regresyon"),
    "E02": ("word", "logreg_balanced", "Kelime TF-IDF + Dengeli Lojistik Regresyon"),
    "E03": ("word", "mnb", "Kelime TF-IDF + Multinomial Naive Bayes"),
    "E04": ("char", "logreg", "Karakter TF-IDF + Lojistik Regresyon"),
    "E05": ("char", "logreg_balanced", "Karakter TF-IDF + Dengeli Lojistik Regresyon"),
    "E06": ("char", "mnb", "Karakter TF-IDF + Multinomial Naive Bayes"),
}


class TrainingDataError(ValueError):
    """Bölme veya eğitim verisi beklenen dondurulmuş durumda değilse yükselir."""


def make_classifier(kind: str, *, seed: int = config.RANDOM_SEED, max_iter: int = LOGREG_MAX_ITER):
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    if kind in ("logreg", "logreg_balanced"):
        # class_weight="balanced" ağırlıkları fit sırasında yalnızca eğitim etiketlerinden hesaplanır.
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=max_iter,
            class_weight="balanced" if kind == "logreg_balanced" else None,
            random_state=seed,
        )
    if kind == "mnb":
        return MultinomialNB(alpha=1.0)
    raise ValueError(f"Bilinmeyen sınıflandırıcı türü: {kind}")


def classifier_config(model: Any) -> dict[str, Any]:
    keys = ("C", "solver", "max_iter", "class_weight", "random_state", "alpha", "strategy")
    params = model.get_params()
    return {"class": type(model).__name__, **{k: params[k] for k in keys if k in params}}


def verify_frozen_split(
    connection: sqlite3.Connection,
    expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT,
) -> dict[str, Any]:
    """Tüm atamaların tam olduğunu ve G06 fingerprint'inin değişmediğini doğrular.

    Fingerprint yalnızca kimlik ve split sütunlarından hesaplanır; metin okunmaz.
    """
    total = require_complete_splits(connection)
    ids = pd.read_sql_query(
        "SELECT review_id, source_row_id, text_group_id, split FROM gold_model_ready", connection
    )
    actual = _fingerprint(ids, ["review_id", "source_row_id", "text_group_id", "split"])
    if actual != expected_fingerprint:
        raise TrainingDataError("Bölme atama fingerprint'i dondurulmuş G06 değeriyle uyuşmuyor.")
    stored = dict(connection.execute("SELECT key, value FROM etl_metadata").fetchall()).get(
        "g06_assignment_fingerprint"
    )
    if stored != expected_fingerprint:
        raise TrainingDataError("etl_metadata içindeki G06 fingerprint'i eksik veya farklı.")
    counts = ids["split"].value_counts().to_dict()
    return {"assignment_fingerprint": actual, "record_count": total, "partition_counts": counts}


def load_development_data(
    connection: sqlite3.Connection,
    partitions: tuple[str, ...] = DEVELOPMENT_PARTITIONS,
) -> dict[str, pd.DataFrame]:
    """Yalnızca train/validation metinlerini ve hedefini yükler; test talebini reddeder."""
    if not partitions or not set(partitions).issubset(DEVELOPMENT_PARTITIONS):
        raise TrainingDataError("Geliştirme aşamasında yalnızca train/validation yüklenebilir.")
    placeholders = ",".join("?" for _ in partitions)
    frame = pd.read_sql_query(
        "SELECT review_id, clean_text, sentiment_label, text_group_id, split FROM gold_text_model_input "
        f"WHERE split IN ({placeholders}) ORDER BY review_id",
        connection,
        params=list(partitions),
    )
    if frame["split"].isin(["test"]).any():
        raise TrainingDataError("Geliştirme verisine test kaydı karıştı.")
    result = {}
    for name in partitions:
        subset = frame.loc[frame["split"].eq(name), ["review_id", "clean_text", "sentiment_label", "text_group_id"]]
        if subset.empty or set(subset["sentiment_label"]) != set(CLASS_ORDER):
            raise TrainingDataError(f"{name} bölümü boş veya üç sınıfı içermiyor.")
        result[name] = subset.reset_index(drop=True)
    return result


def _fit_with_warnings(model: Any, x_train, y_train) -> tuple[Any, list[str], float]:
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)
    seconds = time.perf_counter() - started
    messages = [str(w.message).splitlines()[0] for w in caught if issubclass(w.category, ConvergenceWarning)]
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return model, messages, seconds


def train_and_evaluate(
    experiment_id: str,
    x_train,
    y_train,
    x_validation,
    y_validation,
    *,
    seed: int = config.RANDOM_SEED,
) -> tuple[Any, dict[str, Any]]:
    representation, kind, description = EXPERIMENTS[experiment_id]
    model = make_classifier(kind, seed=seed)
    model, convergence, train_seconds = _fit_with_warnings(model, x_train, y_train)
    retried = False
    if convergence and kind.startswith("logreg"):
        # Sınırlı düzeltme: bir kez daha yüksek iterasyon limitiyle yeniden eğit.
        retried = True
        model = make_classifier(kind, seed=seed, max_iter=LOGREG_RETRY_MAX_ITER)
        model, retry_convergence, retry_seconds = _fit_with_warnings(model, x_train, y_train)
        train_seconds += retry_seconds
    else:
        retry_convergence = []
    started = time.perf_counter()
    predictions = model.predict(x_validation)
    inference_seconds = time.perf_counter() - started
    result = {
        "experiment_id": experiment_id,
        "description": description,
        "representation": representation or "yok (yalnızca eğitim etiket dağılımı)",
        "classifier": classifier_config(model),
        "train_seconds": round(train_seconds, 3),
        "validation_inference_seconds": round(inference_seconds, 3),
        "iterations": [int(v) for v in getattr(model, "n_iter_", [])] or None,
        "convergence": {
            "initial_warnings": convergence,
            "retried_with_max_iter": LOGREG_RETRY_MAX_ITER if retried else None,
            "final_warnings": retry_convergence if retried else convergence,
            "converged": not (retry_convergence if retried else convergence),
        },
        "validation": evaluate_predictions(list(y_validation), list(predictions)),
    }
    return model, result


def load_experiment(experiment_id: str, artifacts_dir: Path | None = None) -> tuple[Any, Any]:
    """Kaydedilmiş (vektörleştirici, model) çiftini manifest eşlemesine göre yükler."""
    base = (artifacts_dir or config.MODELS_DIR) / ARTIFACT_SUBDIR
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["experiments"][experiment_id]
    model = joblib.load(base / entry["model_path"])
    vectorizer = (
        joblib.load(base / manifest["vectorizers"][entry["representation"]]["path"])
        if entry["representation"] in manifest["vectorizers"]
        else None
    )
    return vectorizer, model


def predict_texts(raw_texts: list[object], experiment_id: str, artifacts_dir: Path | None = None) -> list[str]:
    """Ham metinleri G04 ön işlemesiyle temizleyip seçili deneyin modeliyle tahmin eder."""
    vectorizer, model = load_experiment(experiment_id, artifacts_dir)
    if vectorizer is None:
        raise ValueError("Çoğunluk tabanı metin tabanlı çıkarım için kullanılamaz.")
    return list(model.predict(vectorizer.transform(prepare_inference_texts(raw_texts))))


def _dump(obj: Any, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
    return path.stat().st_size


def run_experiments(
    *,
    database_path: Path | None = None,
    artifacts_dir: Path | None = None,
    metrics_dir: Path | None = None,
    expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT,
    experiment_ids: tuple[str, ...] = tuple(EXPERIMENTS),
    seed: int = config.RANDOM_SEED,
    progress=print,
) -> dict[str, Any]:
    started_total = time.perf_counter()
    database_path = database_path or config.DB_PATH
    artifact_base = (artifacts_dir or config.MODELS_DIR) / ARTIFACT_SUBDIR
    metrics_dir = metrics_dir or config.METRICS_DIR

    with sqlite3.connect(database_path) as connection:
        split_check = verify_frozen_split(connection, expected_fingerprint)
        data = load_development_data(connection)
    train, validation = data["train"], data["validation"]
    y_train, y_validation = train["sentiment_label"].to_numpy(), validation["sentiment_label"].to_numpy()
    progress(f"Bölme doğrulandı: train {len(train):,}, validation {len(validation):,} (test metni okunmadı).")

    feature_summary: dict[str, Any] = {"representations": {}}
    manifest: dict[str, Any] = {
        "assignment_fingerprint": split_check["assignment_fingerprint"],
        "random_seed": seed,
        "vectorizers": {},
        "experiments": {},
    }
    results: list[dict[str, Any]] = []
    needed = {EXPERIMENTS[e][0] for e in experiment_ids if EXPERIMENTS[e][0]}

    with threadpool_limits(limits=THREAD_LIMIT):
        if "E00" in experiment_ids:
            model, result = train_and_evaluate(
                "E00", train[["clean_text"]], y_train, validation[["clean_text"]], y_validation, seed=seed
            )
            size = _dump(model, artifact_base / "models" / "E00_majority.joblib")
            manifest["experiments"]["E00"] = {"representation": "none", "model_path": "models/E00_majority.joblib", "bytes": size}
            results.append(result)
            _report(progress, result)

        for representation in ("word", "char"):
            if representation not in needed:
                continue
            vectorizer, x_train, x_validation, stats = fit_representation(
                representation, train["clean_text"], validation["clean_text"]
            )
            feature_summary["representations"][representation] = stats
            vec_rel = f"vectorizers/{representation}_tfidf.joblib"
            vec_size = _dump(vectorizer, artifact_base / vec_rel)
            manifest["vectorizers"][representation] = {
                "path": vec_rel,
                "bytes": vec_size,
                "vocabulary_size": stats["vocabulary_size"],
            }
            progress(
                f"{representation} TF-IDF: sözlük {stats['vocabulary_size']:,}, "
                f"train {stats['train_matrix']['shape']}, fit {stats['fit_transform_train_seconds']} sn."
            )
            for experiment_id in experiment_ids:
                if EXPERIMENTS[experiment_id][0] != representation:
                    continue
                model, result = train_and_evaluate(
                    experiment_id, x_train, y_train, x_validation, y_validation, seed=seed
                )
                rel = f"models/{experiment_id}_{representation}_{EXPERIMENTS[experiment_id][1]}.joblib"
                size = _dump(model, artifact_base / rel)
                manifest["experiments"][experiment_id] = {
                    "representation": representation,
                    "model_path": rel,
                    "bytes": size,
                }
                results.append(result)
                _report(progress, result)
            del x_train, x_validation, vectorizer

    results.sort(key=lambda r: r["experiment_id"])
    ranked = sorted(results, key=lambda r: r["validation"]["macro_f1"], reverse=True)
    total_seconds = round(time.perf_counter() - started_total, 3)
    experiments_report = {
        "pipeline": "SentimentTR G07-G08 baseline experiments",
        "evaluation_partition": "validation",
        "test_partition_accessed": False,
        "primary_metric": "macro_f1",
        "class_order": list(CLASS_ORDER),
        "split": {**split_check, "train_count": len(train), "validation_count": len(validation)},
        "train_class_counts": {c: int((y_train == c).sum()) for c in CLASS_ORDER},
        "validation_class_counts": {c: int((y_validation == c).sum()) for c in CLASS_ORDER},
        "random_seed": seed,
        "thread_limit": THREAD_LIMIT,
        "experiments": results,
        "ranking_by_validation_macro_f1": [r["experiment_id"] for r in ranked],
        "provisional_validation_leader": ranked[0]["experiment_id"],
        "artifacts": manifest,
        "total_seconds": total_seconds,
    }
    feature_summary.update(
        {
            "pipeline": "SentimentTR G07 TF-IDF features",
            "input_column": "clean_text",
            "fit_partition": "train",
            "transform_partitions": ["validation"],
            "assignment_fingerprint": split_check["assignment_fingerprint"],
        }
    )
    metrics_dir.mkdir(parents=True, exist_ok=True)
    artifact_base.mkdir(parents=True, exist_ok=True)
    _write_json(metrics_dir / "feature_summary.json", feature_summary)
    _write_json(metrics_dir / "baseline_experiments.json", experiments_report)
    _write_json(artifact_base / "manifest.json", manifest)
    comparison = pd.DataFrame(
        [
            {
                "experiment_id": r["experiment_id"],
                "description": r["description"],
                "accuracy": r["validation"]["accuracy"],
                "macro_f1": r["validation"]["macro_f1"],
                "weighted_f1": r["validation"]["weighted_f1"],
                **{f"f1_{c}": r["validation"]["per_class"][c]["f1"] for c in CLASS_ORDER},
                **{f"recall_{c}": r["validation"]["per_class"][c]["recall"] for c in CLASS_ORDER},
                "train_seconds": r["train_seconds"],
                "validation_inference_seconds": r["validation_inference_seconds"],
            }
            for r in results
        ]
    )
    comparison.to_csv(metrics_dir / "baseline_comparison.csv", index=False, encoding="utf-8", lineterminator="\n")
    progress(f"Tamamlandı: geçici lider {ranked[0]['experiment_id']}; toplam {total_seconds} sn.")
    return experiments_report


def _report(progress, result: dict[str, Any]) -> None:
    v = result["validation"]
    progress(
        f"{result['experiment_id']} {result['description']}: acc {v['accuracy']:.4f}, "
        f"macro-F1 {v['macro_f1']:.4f}, Nötr F1 {v['per_class']['Nötr']['f1']:.4f}, "
        f"eğitim {result['train_seconds']} sn, yakınsama {result['convergence']['converged']}"
    )


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentimentTR G07-G08 TF-IDF taban deneyleri.")
    parser.parse_args(argv)
    try:
        run_experiments(progress=lambda message: print(message, flush=True))
    except (TrainingDataError, sqlite3.Error, OSError) as error:
        print(f"G08 başarısız: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
