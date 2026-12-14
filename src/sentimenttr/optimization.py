"""G09: aşamalı, sınırlı ve kanıta dayalı model optimizasyonu (yalnızca train/validation).

Aşamalar (seçim kuralları kodda sabittir, elle müdahale yoktur):
  S1  Sınıflandırıcı/temsil taraması (C=1): LinearSVC, birleşik LR, MNB/ComplementNB.
  S2  Özellik alternatifleri ve kelime–karakter ağırlıkları (S1'in en iyi doğrusal yapılandırmasıyla).
  S3  En iyi temsilde odaklı C × sınıf ağırlığı üssü taraması (LR ve LinearSVC).
  S4  NB-SVM (log-sayım oranı) ve LR+SVC skor topluluğu.
  S5  İlk iki aday için eğitim içi grup-ayrık 3 katlı CV (TF-IDF her katta yeniden fit edilir);
      karar ofsetleri ve güvenilirlik kalibrasyonu yalnızca bu OOF eğitim tahminlerinden öğrenilir.
  S6  Ofsetli kural validation'da bir kez ölçülür; nihai seçim CV'den geçen adaylar arasında yapılır.

Test bölümünün metinleri hiçbir aşamada okunmaz.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.features import (
    CombinedVectorizer,
    build_vectorizer,
    matrix_stats,
    public_params,
)
from sentimenttr.inference import MODEL_FILENAME, SentimentModel, confidence_level
from sentimenttr.models import (
    LABELS,
    ScoreEnsemble,
    balanced_class_weights,
    decision_scores,
    make_estimator,
    offset_vector,
    predict_from_scores,
)
from sentimenttr.training import (
    EXPECTED_ASSIGNMENT_FINGERPRINT,
    THREAD_LIMIT,
    _fit_with_warnings,
    load_development_data,
    verify_frozen_split,
)

TIE_TOLERANCE = 0.005
CV_FOLDS = 3
OFFSET_GRID = np.round(np.arange(-1.0, 1.0001, 0.1), 2)
G08_REFERENCES = ("E01", "E02", "E04", "E05")
SMOKE_TEXTS = [
    ("Açıkça olumlu", "Ürün harika, çok memnun kaldım. Herkese tavsiye ederim!"),
    ("Açıkça olumsuz", "Berbat bir ürün, iki günde bozuldu. Param çöpe gitti."),
    ("Nötr / karışık", "Fiyatına göre idare eder, ne çok iyi ne çok kötü."),
    ("Olumsuzlama", "Hiç beğenmedim, kumaşı kaliteli değil."),
    ("Olumsuzlama (olumlu)", "Fena değil, beklediğimden kötü çıkmadı."),
    ("Gayriresmî yazım", "cok guzel yaaa bayildimmm"),
    ("Kısa metin", "güzel"),
    ("Emoji", "😍😍 süper"),
    ("Emoji (olumsuz)", "kargo geç geldi 😡"),
    ("Boş", ""),
    ("Yalnızca boşluk", "   "),
    ("Metin olmayan", None),
]


def rep_key(rep: tuple[tuple[str, float], ...]) -> str:
    if len(rep) == 1 and rep[0][1] == 1.0:
        return rep[0][0]
    return "+".join(f"{name}×{weight:g}" for name, weight in rep)


def spec_key(spec: dict[str, Any]) -> str:
    return json.dumps({k: spec[k] for k in sorted(spec) if k != "max_iter"}, sort_keys=True)


def fast_macro_f1(y_true_idx: np.ndarray, y_pred_idx: np.ndarray, k: int = 3) -> float:
    cm = np.bincount(y_true_idx * k + y_pred_idx, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(k), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(k), where=cm.sum(axis=1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def label_index(labels) -> np.ndarray:
    lookup = {label: i for i, label in enumerate(CLASS_ORDER)}
    return np.array([lookup[label] for label in labels], dtype=np.int64)


def select_offsets(scores: np.ndarray, y_true, grid: np.ndarray = OFFSET_GRID) -> tuple[dict[str, float], float]:
    """Nötr ve Olumsuz için sabit ızgarada en iyi ofseti seçer (Olumlu referans = 0).

    Eşitlikte en küçük toplam mutlak ofset, sonra sözlük sırası seçilir (deterministik).
    """
    y_idx = label_index(y_true)
    best_key, best = None, (0.0, 0.0, 0.0)
    for neg in grid:
        for neu in grid:
            score = fast_macro_f1(y_idx, np.argmax(scores + np.array([neg, neu, 0.0]), axis=1))
            key = (round(score, 10), -(abs(neg) + abs(neu)))
            if best_key is None or key > best_key:  # katı ">" → ızgara sırasında ilk eşit kazanır
                best_key, best = key, (float(neg), float(neu), score)
    return {"Olumsuz": best[0], "Nötr": best[1], "Olumlu": 0.0}, best[2]


def fit_reliability(scores: np.ndarray, y_true, offsets: dict[str, float]) -> IsotonicRegression:
    adjusted = scores + offset_vector(offsets)
    order = np.sort(adjusted, axis=1)
    margins = order[:, -1] - order[:, -2]
    correct = (LABELS[np.argmax(adjusted, axis=1)] == np.asarray(y_true)).astype(float)
    return IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(margins, correct)


def reliability_report(calibrator, scores: np.ndarray, y_true, offsets, known_features: np.ndarray) -> dict[str, Any]:
    adjusted = scores + offset_vector(offsets)
    order = np.sort(adjusted, axis=1)
    margins = order[:, -1] - order[:, -2]
    estimate = calibrator.predict(margins)
    correct = (LABELS[np.argmax(adjusted, axis=1)] == np.asarray(y_true)).astype(float)
    bins = np.clip((estimate * 10).astype(int), 0, 9)
    ece = sum(
        abs(estimate[bins == b].mean() - correct[bins == b].mean()) * np.mean(bins == b)
        for b in range(10)
        if np.any(bins == b)
    )
    levels = np.array([confidence_level(float(e), int(k)) for e, k in zip(estimate, known_features)])
    return {
        "expected_calibration_error_10_bins": round(float(ece), 4),
        "brier_score": round(float(np.mean((estimate - correct) ** 2)), 4),
        "mean_estimated_reliability": round(float(estimate.mean()), 4),
        "observed_accuracy": round(float(correct.mean()), 4),
        "by_confidence_level": {
            level: {
                "share": round(float(np.mean(levels == level)), 4),
                "accuracy": round(float(correct[levels == level].mean()), 4) if np.any(levels == level) else None,
                "count": int(np.sum(levels == level)),
            }
            for level in ("Yüksek", "Orta", "Düşük")
        },
    }


class Workspace:
    """Matrisleri, modelleri ve deney kaydını tek yerde tutar; tekrar eğitimi önler."""

    def __init__(self, train: pd.DataFrame, validation: pd.DataFrame, seed: int, progress):
        self.train_texts = train["clean_text"].tolist()
        self.val_texts = validation["clean_text"].tolist()
        self.y_train = train["sentiment_label"].to_numpy()
        self.y_val = validation["sentiment_label"].to_numpy()
        self.groups = train["text_group_id"].to_numpy()
        self.seed = seed
        self.progress = progress
        self.vectorizers: dict[str, Any] = {}
        self.vectorizer_stats: dict[str, Any] = {}
        self.block_matrices: dict[str, tuple[Any, Any]] = {}
        self.matrices: dict[str, tuple[Any, Any]] = {}
        self.models: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []
        self.val_scores: dict[str, np.ndarray] = {}
        self._seen: dict[tuple[str, str], str] = {}
        self.id_prefix = "G09"

    # --- temsiller -------------------------------------------------------
    def add_vectorizer(self, name: str, fitted=None, source: str = "G09 (yalnızca train)") -> None:
        started = time.perf_counter()
        vectorizer = fitted if fitted is not None else build_vectorizer(name).fit(self.train_texts)
        fit_seconds = time.perf_counter() - started
        x_train = vectorizer.transform(self.train_texts).tocsr()
        x_val = vectorizer.transform(self.val_texts).tocsr()
        if hasattr(vectorizer, "stop_words_"):
            vectorizer.stop_words_ = None
        self.vectorizers[name] = vectorizer
        self.block_matrices[name] = (x_train, x_val)
        self.vectorizer_stats[name] = {
            "source": source,
            "config": public_params(name),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "fit_seconds": round(fit_seconds, 3) if fitted is None else None,
            "train_matrix": matrix_stats(x_train),
            "validation_matrix": matrix_stats(x_val),
        }
        self.progress(
            f"  Temsil {name}: sözlük {len(vectorizer.vocabulary_):,}, boş train satırı "
            f"{self.vectorizer_stats[name]['train_matrix']['empty_rows']}, boş validation satırı "
            f"{self.vectorizer_stats[name]['validation_matrix']['empty_rows']}"
        )

    def matrix(self, rep: tuple[tuple[str, float], ...]):
        key = rep_key(rep)
        if key not in self.matrices:
            from scipy import sparse

            parts_train, parts_val = [], []
            for name, weight in rep:
                if name in self.block_matrices:
                    x_train, x_val = self.block_matrices[name]
                else:  # bellek için bırakılmış blok: fit edilmiş vektörleştiriciden yeniden dönüştür
                    vectorizer = self.vectorizers[name]
                    x_train, x_val = vectorizer.transform(self.train_texts).tocsr(), vectorizer.transform(self.val_texts).tocsr()
                factor = np.float32(weight)
                parts_train.append(x_train * factor if weight != 1.0 else x_train)
                parts_val.append(x_val * factor if weight != 1.0 else x_val)
            if len(rep) == 1:
                self.matrices[key] = (parts_train[0], parts_val[0])
            else:
                self.matrices[key] = (
                    sparse.hstack(parts_train, format="csr", dtype=np.float32),
                    sparse.hstack(parts_val, format="csr", dtype=np.float32),
                )
        return self.matrices[key]

    def combined_vectorizer(self, rep) -> CombinedVectorizer:
        return CombinedVectorizer([(name, self.vectorizers[name], weight) for name, weight in rep])

    # --- değerlendirme ---------------------------------------------------
    def _record(self, *, stage, rep, spec, model, scores_val, train_seconds, inference_seconds,
                convergence, note="", offsets=None, reference=None) -> dict[str, Any]:
        x_train, _ = self.matrix(rep)
        pred_val = predict_from_scores(scores_val, offsets)
        pred_train = predict_from_scores(decision_scores(model, x_train), offsets)
        val = evaluate_predictions(list(self.y_val), list(pred_val))
        train = evaluate_predictions(list(self.y_train), list(pred_train))
        cm = val["confusion_matrix"]["values"]
        candidate_id = reference or f"{self.id_prefix}-{sum(1 for r in self.records if not r['is_reference'] and r['candidate_id'].startswith(self.id_prefix + '-')) + 1:03d}"
        record = {
            "candidate_id": candidate_id,
            "is_reference": reference is not None,
            "stage": stage,
            "note": note,
            "representation": rep_key(rep),
            "representation_blocks": [{"name": n, "weight": w} for n, w in rep],
            "n_features": int(x_train.shape[1]),
            "classifier": spec,
            "class_weights": balanced_class_weights(self.y_train, spec.get("class_weight_power", 0.0))
            if spec.get("family") in ("lr", "svc", "nbsvm")
            else None,
            "decision_rule": {"type": "argmax(skor + ofset)" if offsets else "argmax(skor)", "offsets": offsets},
            "train_seconds": round(train_seconds, 3),
            "validation_inference_seconds": round(inference_seconds, 3),
            "convergence": convergence,
            "validation": val,
            "train": {
                "accuracy": train["accuracy"],
                "macro_f1": train["macro_f1"],
                "weighted_f1": train["weighted_f1"],
                "per_class_f1": {c: train["per_class"][c]["f1"] for c in CLASS_ORDER},
            },
            "generalization_gap": {
                "accuracy": round(train["accuracy"] - val["accuracy"], 6),
                "macro_f1": round(train["macro_f1"] - val["macro_f1"], 6),
                "per_class_f1": {
                    c: round(train["per_class"][c]["f1"] - val["per_class"][c]["f1"], 6) for c in CLASS_ORDER
                },
            },
            "error_flows": {
                "Olumlu→Nötr": cm[2][1],
                "Olumlu→Olumsuz": cm[2][0],
                "Nötr→Olumlu": cm[1][2],
                "Nötr→Olumsuz": cm[1][0],
                "Olumsuz→Olumlu": cm[0][2],
                "Olumsuz→Nötr": cm[0][1],
            },
        }
        self.records.append(record)
        self.models[candidate_id] = model
        self.val_scores[candidate_id] = scores_val
        v = val
        self.progress(
            f"  {candidate_id} [{stage}] {rep_key(rep)} {_spec_label(spec)}{' +ofset' if offsets else ''}: "
            f"macro-F1 {v['macro_f1']:.4f} | acc {v['accuracy']:.4f} | Olumsuz {v['per_class']['Olumsuz']['f1']:.3f} "
            f"| Nötr {v['per_class']['Nötr']['f1']:.3f} | Olumlu {v['per_class']['Olumlu']['f1']:.3f} "
            f"| train macro {train['macro_f1']:.3f} | {train_seconds:.1f} sn"
        )
        return record

    def evaluate(self, stage: str, rep, spec: dict[str, Any], note: str = "") -> dict[str, Any]:
        key = (rep_key(rep), spec_key(spec))
        if key in self._seen:
            return self.get(self._seen[key])
        x_train, x_val = self.matrix(rep)
        model, initial, seconds = _fit_with_warnings(make_estimator(spec, self.y_train, self.seed), x_train, self.y_train)
        final, retried = initial, None
        if initial and spec["family"] in ("lr", "svc", "nbsvm", "ordinal", "hierarchical"):
            retried = spec.get("max_iter", 2000 if spec["family"] == "lr" else 5000) * 4
            spec_retry = {**spec, "max_iter": retried}
            model, final, extra = _fit_with_warnings(make_estimator(spec_retry, self.y_train, self.seed), x_train, self.y_train)
            seconds += extra
        started = time.perf_counter()
        scores = decision_scores(model, x_val)
        inference = time.perf_counter() - started
        record = self._record(
            stage=stage, rep=rep, spec=spec, model=model, scores_val=scores, train_seconds=seconds,
            inference_seconds=inference, note=note,
            convergence={"initial_warnings": initial, "retried_with_max_iter": retried,
                         "final_warnings": final, "converged": not final},
        )
        self._seen[key] = record["candidate_id"]
        return record

    def evaluate_ensemble(self, stage: str, rep, member_ids: list[str]) -> dict[str, Any]:
        x_train, x_val = self.matrix(rep)
        members = [self.models[m] for m in member_ids]
        started = time.perf_counter()
        ensemble = ScoreEnsemble.from_training(members, x_train)
        seconds = time.perf_counter() - started + sum(self.get(m)["train_seconds"] for m in member_ids)
        started = time.perf_counter()
        scores = ensemble.decision_function(x_val)
        inference = time.perf_counter() - started
        spec = {"family": "ensemble", "members": [self.get(m)["classifier"] for m in member_ids], "member_ids": member_ids}
        return self._record(
            stage=stage, rep=rep, spec=spec, model=ensemble, scores_val=scores, train_seconds=seconds,
            inference_seconds=inference, note="Standartlaştırılmış skor ortalaması (istatistikler yalnızca train)",
            convergence={"initial_warnings": [], "retried_with_max_iter": None, "final_warnings": [], "converged": True},
        )

    def register_reference(self, experiment_id: str, rep, spec, model) -> dict[str, Any]:
        _, x_val = self.matrix(rep)
        started = time.perf_counter()
        scores = decision_scores(model, x_val)
        inference = time.perf_counter() - started
        record = self._record(
            stage="G08 referans", rep=rep, spec=spec, model=model, scores_val=scores, train_seconds=0.0,
            inference_seconds=inference, reference=experiment_id,
            note="G08 artefaktı yüklendi, yeniden eğitilmedi",
            convergence={"initial_warnings": [], "retried_with_max_iter": None, "final_warnings": [], "converged": True},
        )
        self._seen[(rep_key(rep), spec_key(spec))] = experiment_id
        return record

    def get(self, candidate_id: str) -> dict[str, Any]:
        return next(r for r in self.records if r["candidate_id"] == candidate_id)

    def best(self, predicate=lambda r: True) -> dict[str, Any]:
        return select_best([r for r in self.records if predicate(r)])


def _extend_at_boundary(ws: Workspace, rep, family: str, grid, predicate) -> list[str]:
    """En iyi değer ızgara sınırındaysa sınırlı uzatma (en fazla 2 C adımı + 1 ağırlık adımı).

    C alt sınırdaysa yarıya indirilir (iyileşme sürdükçe, en fazla iki kez); üst sınırdaysa
    iki katına çıkarılır (bir kez). Ağırlık üssü sınırdaysa 0,25 dışarı kaydırılır (bir kez).
    """
    c_grid, p_grid = grid
    best = ws.best(predicate)
    added: list[str] = []
    c_value, power = best["classifier"]["C"], best["classifier"]["class_weight_power"]
    if c_value == min(c_grid) or c_value == max(c_grid):
        factors = (0.5, 0.25) if c_value == min(c_grid) else (2.0,)
        for factor in factors:
            record = ws.evaluate("S3b", rep, {"family": family, "C": round(c_value * factor, 6), "class_weight_power": power}, note="Izgara sınırı uzatması (C)")
            added.append(record["candidate_id"])
            if record["validation"]["macro_f1"] <= best["validation"]["macro_f1"]:
                break
            best = record
    best = ws.best(predicate)
    c_value, power = best["classifier"]["C"], best["classifier"]["class_weight_power"]
    if power in (min(p_grid), max(p_grid)) and len(p_grid) > 1 or len(p_grid) == 1:
        new_power = power + 0.25 if power == max(p_grid) else power - 0.25
        if new_power >= 0:
            record = ws.evaluate("S3b", rep, {"family": family, "C": c_value, "class_weight_power": new_power}, note="Izgara sınırı uzatması (ağırlık üssü)")
            added.append(record["candidate_id"])
    return added


def _spec_label(spec: dict[str, Any]) -> str:
    family = spec["family"]
    if family in ("mnb", "cnb"):
        return f"{family}(alpha={spec['alpha']})"
    if family == "ensemble":
        return "ensemble(" + ",".join(spec["member_ids"]) + ")"
    if family == "mlp":
        return f"mlp(gizli={spec['hidden']}, alpha={spec['alpha']}, erken durdurma)"
    if family == "score_fusion":
        return f"skor_füzyonu({spec['lexical']}+{spec['semantic']}, w={spec['semantic_weight']})"
    return f"{family}(C={spec['C']}, w^{spec.get('class_weight_power', 0)})"


def select_best(records: list[dict[str, Any]], tolerance: float = TIE_TOLERANCE) -> dict[str, Any]:
    """Seçim kuralı (önceden tanımlı, deterministik):

    1. En yüksek validation Macro-F1.
    2. Ondan en fazla ``tolerance`` geride kalanlar pratikte eşit sayılır; aralarında sırasıyla
       Nötr+Olumsuz F1 toplamı (yüksek), train–validation Macro-F1 açığı (düşük),
       validation çıkarım süresi (düşük) ve aday kimliği ile karar verilir.
    """
    if not records:
        raise ValueError("Seçilecek aday yok.")
    top = max(r["validation"]["macro_f1"] for r in records)
    tied = [r for r in records if r["validation"]["macro_f1"] >= top - tolerance]
    return sorted(
        tied,
        key=lambda r: (
            -(r["validation"]["per_class"]["Nötr"]["f1"] + r["validation"]["per_class"]["Olumsuz"]["f1"]),
            abs(r["generalization_gap"]["macro_f1"]),
            r["validation_inference_seconds"],
            r["candidate_id"],
        ),
    )[0]


def group_cv(ws: Workspace, record: dict[str, Any], folds: int = CV_FOLDS) -> dict[str, Any]:
    """Eğitim bölümü içinde text_group_id ile grup-ayrık, tabakalı CV.

    Her katta TF-IDF, NB oranları, sınıf ağırlıkları ve sınıflandırıcı yalnızca kat-eğitiminde
    yeniden fit edilir. Tam train üzerinde fit edilmiş hiçbir vektörleştirici kullanılmaz.
    """
    rep = tuple((b["name"], b["weight"]) for b in record["representation_blocks"])
    spec = record["classifier"]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=ws.seed)
    texts = np.array(ws.train_texts, dtype=object)
    oof = np.zeros((len(texts), len(CLASS_ORDER)))
    fold_results = []
    started = time.perf_counter()
    for fold, (fit_idx, held_idx) in enumerate(splitter.split(texts, ws.y_train, groups=ws.groups)):
        if set(ws.groups[fit_idx]) & set(ws.groups[held_idx]):
            raise RuntimeError("CV katlarında text_group_id sızıntısı.")
        vectorizer = CombinedVectorizer(
            [(name, build_vectorizer(name).fit(texts[fit_idx].tolist()), weight) for name, weight in rep]
        )
        x_fit = vectorizer.transform(texts[fit_idx].tolist())
        x_held = vectorizer.transform(texts[held_idx].tolist())
        y_fit = ws.y_train[fit_idx]
        if spec["family"] == "ensemble":
            members = [make_estimator(s, y_fit, ws.seed).fit(x_fit, y_fit) for s in spec["members"]]
            model = ScoreEnsemble.from_training(members, x_fit)
        else:
            model = make_estimator(spec, y_fit, ws.seed).fit(x_fit, y_fit)
        scores = decision_scores(model, x_held)
        oof[held_idx] = scores
        metrics = evaluate_predictions(list(ws.y_train[held_idx]), list(predict_from_scores(scores)))
        fold_results.append(
            {
                "fold": fold,
                "fit_records": int(len(fit_idx)),
                "held_out_records": int(len(held_idx)),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "per_class_f1": {c: metrics["per_class"][c]["f1"] for c in CLASS_ORDER},
            }
        )
        ws.progress(f"    CV {record['candidate_id']} kat {fold + 1}/{folds}: macro-F1 {metrics['macro_f1']:.4f}")
    macro = np.array([f["macro_f1"] for f in fold_results])
    per_class = {
        c: {
            "mean": round(float(np.mean([f["per_class_f1"][c] for f in fold_results])), 4),
            "std": round(float(np.std([f["per_class_f1"][c] for f in fold_results], ddof=1)), 4),
        }
        for c in CLASS_ORDER
    }
    return {
        "candidate_id": record["candidate_id"],
        "folds": fold_results,
        "macro_f1_mean": round(float(macro.mean()), 4),
        "macro_f1_std": round(float(macro.std(ddof=1)), 4),
        "per_class_f1": per_class,
        "seconds": round(time.perf_counter() - started, 1),
        "_oof_scores": oof,
    }


def _resources() -> dict[str, Any]:
    result = {}
    for drive in ("C:\\", "D:\\"):
        try:
            usage = shutil.disk_usage(drive)
            result[f"free_gib_{drive[0]}"] = round(usage.free / 2**30, 2)
        except OSError:
            pass
    try:
        import psutil

        result["process_rss_mib"] = round(psutil.Process().memory_info().rss / 2**20, 1)
        result["system_available_mib"] = round(psutil.virtual_memory().available / 2**20, 1)
    except Exception:  # noqa: BLE001 - kaynak ölçümü isteğe bağlıdır
        pass
    return result


def run_optimization(
    *,
    database_path: Path | None = None,
    g08_artifacts: Path | None = None,
    output_dir: Path | None = None,
    metrics_dir: Path | None = None,
    expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT,
    seed: int = config.RANDOM_SEED,
    budget: str = "full",
    progress=print,
) -> dict[str, Any]:
    """``budget='smoke'`` yalnızca sentetik testler için küçültülmüş tarama yapar."""
    started_total = time.perf_counter()
    resources = {"start": _resources()}
    database_path = database_path or config.DB_PATH
    g08_base = (g08_artifacts or config.MODELS_DIR) / "g08"
    output_dir = output_dir or (config.MODELS_DIR / "g09")
    metrics_dir = metrics_dir or config.METRICS_DIR

    with sqlite3.connect(database_path) as connection:
        split_check = verify_frozen_split(connection, expected_fingerprint)
        data = load_development_data(connection)
    ws = Workspace(data["train"], data["validation"], seed, progress)
    progress(f"Bölme doğrulandı ({split_check['assignment_fingerprint'][:12]}…); train {len(ws.y_train):,}, validation {len(ws.y_val):,}; test metni okunmadı.")

    g08_manifest = json.loads((g08_base / "manifest.json").read_text(encoding="utf-8"))
    if g08_manifest["assignment_fingerprint"] != expected_fingerprint:
        raise RuntimeError("G08 artefaktları farklı bir bölmeye ait.")
    stage_log: dict[str, Any] = {}
    cv_results: list[dict[str, Any]] = []
    with threadpool_limits(limits=THREAD_LIMIT):
        for name in ("word", "char"):
            ws.add_vectorizer(name, joblib.load(g08_base / g08_manifest["vectorizers"][name]["path"]), source="G08 (yeniden fit edilmedi)")
        W, C = (("word", 1.0),), (("char", 1.0),)
        WC = (("word", 1.0), ("char", 1.0))
        for experiment_id in G08_REFERENCES:
            entry = g08_manifest["experiments"][experiment_id]
            model = joblib.load(g08_base / entry["model_path"])
            rep = W if entry["representation"] == "word" else C
            power = 1.0 if model.get_params()["class_weight"] == "balanced" else 0.0
            ws.register_reference(experiment_id, rep, {"family": "lr", "C": 1.0, "class_weight_power": power}, model)

        # S1 -----------------------------------------------------------------
        progress("S1: sınıflandırıcı ve temsil taraması")
        svc_reps = (W, C, WC) if budget == "full" else (W, WC)
        for rep in svc_reps:
            for power in (0.0, 1.0):
                ws.evaluate("S1", rep, {"family": "svc", "C": 1.0, "class_weight_power": power})
        for power in (0.0, 1.0):
            ws.evaluate("S1", WC, {"family": "lr", "C": 1.0, "class_weight_power": power})
        for alpha in (0.01, 0.1, 0.5):
            ws.evaluate("S1", W, {"family": "mnb", "alpha": alpha})
        for rep in (W, C):
            for alpha in (0.1, 0.5, 1.0):
                ws.evaluate("S1", rep, {"family": "cnb", "alpha": alpha})
        linear = lambda r: r["classifier"]["family"] in ("lr", "svc")  # noqa: E731
        s1_best = ws.best(linear)
        base_spec = {k: s1_best["classifier"][k] for k in ("family", "C", "class_weight_power")}
        stage_log["S1"] = {"leader": s1_best["candidate_id"], "carried_spec": base_spec}
        progress(f"S1 lideri: {s1_best['candidate_id']} → S2 yapılandırması {_spec_label(base_spec)}; {_resources()}")

        # S2 -----------------------------------------------------------------
        progress("S2: özellik alternatifleri ve kelime–karakter ağırlıkları")
        variants = ("word_1_3", "word_df1", "char_wb_2_5") if budget == "full" else ("word_1_3",)
        for name in variants:
            ws.add_vectorizer(name)
            ws.evaluate("S2", ((name, 1.0),), base_spec)
        for rep in (W, C):
            ws.evaluate("S2", rep, base_spec)
        same_spec = lambda r: spec_key(r["classifier"]) == spec_key(base_spec)  # noqa: E731
        single = lambda prefix: lambda r: same_spec(r) and len(r["representation_blocks"]) == 1 and r["representation"].startswith(prefix)  # noqa: E731
        best_word = ws.best(single("word"))["representation"]
        best_char = ws.best(single("char"))["representation"]
        for ww, wc in ((1.0, 1.0), (1.0, 0.5), (0.5, 1.0)):
            ws.evaluate("S2", ((best_word, ww), (best_char, wc)), base_spec)
        s2_best = ws.best(same_spec)
        R = tuple((b["name"], b["weight"]) for b in s2_best["representation_blocks"])
        stage_log["S2"] = {"best_word": best_word, "best_char": best_char, "leader": s2_best["candidate_id"], "selected_representation": rep_key(R)}
        progress(f"S2 lideri: {s2_best['candidate_id']} temsil {rep_key(R)}; {_resources()}")

        # S3 -----------------------------------------------------------------
        progress("S3: C × sınıf ağırlığı üssü (odaklı)")
        svc_grid = ((0.1, 0.25, 0.5, 1.0), (0.5, 0.75, 1.0)) if budget == "full" else ((0.5,), (0.5,))
        lr_grid = ((1.0, 2.0, 4.0), (0.5, 0.75)) if budget == "full" else ((1.0,), (0.5,))
        for c_value in svc_grid[0]:
            for power in svc_grid[1]:
                ws.evaluate("S3", R, {"family": "svc", "C": c_value, "class_weight_power": power})
        for c_value in lr_grid[0]:
            for power in lr_grid[1]:
                ws.evaluate("S3", R, {"family": "lr", "C": c_value, "class_weight_power": power})
        on_r = lambda family: lambda r: r["representation"] == rep_key(R) and r["classifier"]["family"] == family  # noqa: E731
        extensions = {
            "svc": _extend_at_boundary(ws, R, "svc", svc_grid, on_r("svc")),
            "lr": _extend_at_boundary(ws, R, "lr", lr_grid, on_r("lr")),
        }
        best_svc, best_lr = ws.best(on_r("svc")), ws.best(on_r("lr"))
        stage_log["S3"] = {"best_svc": best_svc["candidate_id"], "best_lr": best_lr["candidate_id"], "boundary_extensions": extensions}
        # R dışındaki birleşik matris önbelleklerini bırak (gerekirse bloklardan yeniden kurulur).
        for key in [k for k in ws.matrices if k != rep_key(R) and "+" in k]:
            del ws.matrices[key]
        progress(f"S3: en iyi SVC {best_svc['candidate_id']}, en iyi LR {best_lr['candidate_id']}; {_resources()}")

        # S4 -----------------------------------------------------------------
        progress("S4: NB-SVM ve skor topluluğu")
        power = best_svc["classifier"]["class_weight_power"]
        nbsvm_runs = ((R, 0.1), (R, 0.5), (((best_word, 1.0),), 0.5)) if budget == "full" else ((R, 0.5),)
        for rep, c_value in nbsvm_runs:
            ws.evaluate("S4", rep, {"family": "nbsvm", "C": c_value, "class_weight_power": power, "alpha": 1.0})
        ws.evaluate_ensemble("S4", R, [best_lr["candidate_id"], best_svc["candidate_id"]])
        progress(f"S4 tamamlandı; {_resources()}")

        # S5 -----------------------------------------------------------------
        progress("S5: ilk iki aday için grup-ayrık CV, ofset ve güvenilirlik kalibrasyonu (yalnızca train)")
        pool = [r for r in ws.records if r["classifier"]["family"] not in ("mnb", "cnb")]
        first = select_best(pool)
        second = select_best([r for r in pool if (r["representation"], r["classifier"]["family"]) != (first["representation"], first["classifier"]["family"])])
        robust_ids = []
        calibrators = {}
        for record in (first, second):
            cv = group_cv(ws, record, folds=CV_FOLDS)
            oof = cv.pop("_oof_scores")
            offsets, oof_offset_macro = select_offsets(oof, ws.y_train)
            calibrators[(record["candidate_id"], False)] = fit_reliability(oof, ws.y_train, {})
            calibrators[(record["candidate_id"], True)] = fit_reliability(oof, ws.y_train, offsets)
            cv.update(
                {
                    "oof_macro_f1_without_offsets": round(fast_macro_f1(label_index(ws.y_train), np.argmax(oof, axis=1)), 4),
                    "oof_selected_offsets": offsets,
                    "oof_macro_f1_with_offsets": round(oof_offset_macro, 4),
                    "offset_grid": [float(OFFSET_GRID.min()), float(OFFSET_GRID.max()), 0.1],
                }
            )
            cv_results.append(cv)
            progress(
                f"  CV {record['candidate_id']}: ortalama {cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f}; "
                f"OOF ofsetleri {offsets} (OOF macro {cv['oof_macro_f1_without_offsets']} → {cv['oof_macro_f1_with_offsets']})"
            )
            robust_ids.append(record["candidate_id"])
            # S6: ofsetli kural validation'da bir kez ölçülür
            rep = tuple((b["name"], b["weight"]) for b in record["representation_blocks"])
            offset_record = ws._record(
                stage="S6", rep=rep, spec=record["classifier"], model=ws.models[record["candidate_id"]],
                scores_val=ws.val_scores[record["candidate_id"]], train_seconds=record["train_seconds"],
                inference_seconds=record["validation_inference_seconds"], offsets=offsets,
                note=f"{record['candidate_id']} + OOF-train ile seçilmiş ofset", convergence=record["convergence"],
            )
            offset_record["base_candidate_id"] = record["candidate_id"]
            robust_ids.append(offset_record["candidate_id"])
        stage_log["S5"] = {"cv_candidates": [first["candidate_id"], second["candidate_id"]]}

    # Nihai seçim (yalnızca CV'den geçmiş adaylar arasında) ---------------------
    robust = [ws.get(i) for i in robust_ids]
    selected = select_best(robust)
    base_id = selected.get("base_candidate_id", selected["candidate_id"])
    uses_offsets = bool(selected["decision_rule"]["offsets"])
    rep = tuple((b["name"], b["weight"]) for b in selected["representation_blocks"])
    cv_selected = next(c for c in cv_results if c["candidate_id"] == base_id)
    calibrator = calibrators[(base_id, uses_offsets)]
    _, x_val = ws.matrix(rep)
    reliability = reliability_report(
        calibrator, ws.val_scores[base_id], ws.y_val, selected["decision_rule"]["offsets"], np.asarray(x_val.getnnz(axis=1)).ravel()
    )
    progress(f"Seçilen: {selected['candidate_id']} ({rep_key(rep)}, {_spec_label(selected['classifier'])}{', ofsetli' if uses_offsets else ''})")

    bundle = SentimentModel(
        vectorizer=ws.combined_vectorizer(rep),
        classifier=ws.models[base_id],
        offsets=selected["decision_rule"]["offsets"],
        reliability_calibrator=calibrator,
        metadata={
            "project": "SentimentTR",
            "task": "G09",
            "candidate_id": selected["candidate_id"],
            "base_candidate_id": base_id,
            "assignment_fingerprint": split_check["assignment_fingerprint"],
            "class_order": list(CLASS_ORDER),
            "representation": rep_key(rep),
            "classifier": selected["classifier"],
            "class_weights": selected["class_weights"],
            "offsets": selected["decision_rule"]["offsets"],
            "score_semantics": "Karar skorları olasılık değildir; güvenilirlik eğitim içi OOF tahminlerinden kestirilir.",
        },
    )
    # Paket, aramadaki modelle birebir aynı validation tahminlerini üretmeli.
    bundle_pred = bundle.predict_labels(ws.val_texts)
    expected_pred = predict_from_scores(ws.val_scores[base_id], selected["decision_rule"]["offsets"])
    if not np.array_equal(bundle_pred, expected_pred):
        raise RuntimeError("Kaydedilecek çıkarım paketi arama sonucunu yeniden üretmiyor.")
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / MODEL_FILENAME
    bundle_bytes = bundle.save(bundle_path)
    started = time.perf_counter()
    loaded = SentimentModel.load(bundle_path)
    load_seconds = time.perf_counter() - started
    if not np.array_equal(loaded.predict_labels(ws.val_texts), expected_pred):
        raise RuntimeError("Yüklenen paket farklı tahmin üretiyor.")
    latencies = []
    for _ in range(30):
        t0 = time.perf_counter()
        loaded.predict([SMOKE_TEXTS[0][1]])
        latencies.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    loaded.predict_labels(ws.val_texts)
    batch_seconds = time.perf_counter() - t0
    smoke = []
    for category, text in SMOKE_TEXTS:
        output = loaded.predict([text])[0]
        smoke.append({"category": category, "text": text, **{k: output[k] for k in ("valid", "label", "confidence_level", "estimated_reliability", "decision_margin", "known_feature_count", "message")}})

    resources["end"] = _resources()
    total_seconds = round(time.perf_counter() - started_total, 1)
    g09_records = [r for r in ws.records if not r["is_reference"]]
    reference = {r["candidate_id"]: r for r in ws.records if r["is_reference"]}
    e02 = reference.get("E02")
    sel_val = selected["validation"]
    improvement = None
    if e02:
        base = e02["validation"]["macro_f1"]
        improvement = {
            "baseline": "E02",
            "baseline_macro_f1": base,
            "selected_macro_f1": sel_val["macro_f1"],
            "absolute": round(sel_val["macro_f1"] - base, 6),
            "relative_percent": round((sel_val["macro_f1"] - base) / base * 100, 3),
            "neutral_f1_change": round(sel_val["per_class"]["Nötr"]["f1"] - e02["validation"]["per_class"]["Nötr"]["f1"], 6),
            "negative_f1_change": round(sel_val["per_class"]["Olumsuz"]["f1"] - e02["validation"]["per_class"]["Olumsuz"]["f1"], 6),
            "positive_to_neutral_errors": {"E02": e02["error_flows"]["Olumlu→Nötr"], "selected": selected["error_flows"]["Olumlu→Nötr"]},
        }
    targets = {
        "macro_f1>=0.70": sel_val["macro_f1"] >= 0.70,
        "accuracy>=0.92": sel_val["accuracy"] >= 0.92,
        "neutral_f1>=0.40": sel_val["per_class"]["Nötr"]["f1"] >= 0.40,
        "negative_f1>=0.70": sel_val["per_class"]["Olumsuz"]["f1"] >= 0.70,
        "positive_f1>=0.96": sel_val["per_class"]["Olumlu"]["f1"] >= 0.96,
    }
    report = {
        "pipeline": "SentimentTR G09 optimization",
        "evaluation_partition": "validation",
        "test_partition_accessed": False,
        "primary_metric": "macro_f1",
        "class_order": list(CLASS_ORDER),
        "split": split_check,
        "random_seed": seed,
        "budget": budget,
        "selection_policy": {
            "rule": select_best.__doc__.strip(),
            "tie_tolerance_macro_f1": TIE_TOLERANCE,
            "final_pool": "Yalnızca S5 grup-ayrık CV sağlamlık değerlendirmesinden geçen adaylar ve OOF ofsetli sürümleri",
            "offset_selection": "Ofsetler ve güvenilirlik kalibrasyonu yalnızca eğitim bölümünün OOF skorlarıyla seçildi; validation yalnızca ölçüm için kullanıldı.",
        },
        "candidate_count": {"g09_trained_or_evaluated": len(g09_records), "g08_references": len(reference)},
        "stages": stage_log,
        "representations": ws.vectorizer_stats,
        "experiments": ws.records,
        "cross_validation": cv_results,
        "selected_candidate_id": selected["candidate_id"],
        "improvement_over_g08": improvement,
        "aspirational_targets_met": targets,
        "resources": resources,
        "total_seconds": total_seconds,
    }
    selected_report = {
        "candidate_id": selected["candidate_id"],
        "base_candidate_id": base_id,
        "representation": rep_key(rep),
        "feature_blocks": bundle.vectorizer.describe(),
        "feature_configs": {name: public_params(name) for name, _ in rep},
        "n_features": bundle.vectorizer.n_features,
        "classifier": selected["classifier"],
        "class_weights": selected["class_weights"],
        "decision_rule": selected["decision_rule"],
        "validation": selected["validation"],
        "train": selected["train"],
        "generalization_gap": selected["generalization_gap"],
        "error_flows": selected["error_flows"],
        "cross_validation": cv_selected,
        "reliability": {
            "method": "Karar marjı (en yüksek iki ayarlı skor farkı) → doğru tahmin olasılığı; izotonik regresyon, yalnızca eğitim OOF tahminleriyle fit edildi",
            "levels": {"Yüksek": f">= {0.85}", "Orta": f">= {0.65}", "Düşük": "< 0.65 veya sözlükte tanınan ifade yok"},
            "validation_assessment": reliability,
        },
        "artifact": {
            "path": str(bundle_path.relative_to(config.PROJECT_ROOT)) if bundle_path.is_relative_to(config.PROJECT_ROOT) else bundle_path.name,
            "bytes": bundle_bytes,
            "load_seconds": round(load_seconds, 3),
            "single_prediction_ms_median": round(float(np.median(latencies)) * 1000, 2),
            "validation_batch_seconds": round(batch_seconds, 3),
            "dependencies": _dependency_versions(),
        },
        "assignment_fingerprint": split_check["assignment_fingerprint"],
        "smoke_tests": smoke,
        "frozen": True,
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    _write_json(metrics_dir / "optimization_experiments.json", report)
    _write_json(metrics_dir / "selected_model.json", selected_report)
    _comparison_frame(ws.records).to_csv(metrics_dir / "optimization_comparison.csv", index=False, encoding="utf-8", lineterminator="\n")
    progress(f"G09 tamamlandı: {len(g09_records)} aday, toplam {total_seconds} sn.")
    return {"report": report, "selected": selected_report}


def _comparison_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        v = r["validation"]
        rows.append(
            {
                "candidate_id": r["candidate_id"],
                "stage": r["stage"],
                "representation": r["representation"],
                "classifier": _spec_label(r["classifier"]),
                "offsets": json.dumps(r["decision_rule"]["offsets"], ensure_ascii=False) if r["decision_rule"]["offsets"] else "",
                "accuracy": v["accuracy"],
                "macro_f1": v["macro_f1"],
                "weighted_f1": v["weighted_f1"],
                **{f"precision_{c}": v["per_class"][c]["precision"] for c in CLASS_ORDER},
                **{f"recall_{c}": v["per_class"][c]["recall"] for c in CLASS_ORDER},
                **{f"f1_{c}": v["per_class"][c]["f1"] for c in CLASS_ORDER},
                "train_macro_f1": r["train"]["macro_f1"],
                "gap_macro_f1": r["generalization_gap"]["macro_f1"],
                "positive_to_neutral": r["error_flows"]["Olumlu→Nötr"],
                "train_seconds": r["train_seconds"],
                "validation_inference_seconds": r["validation_inference_seconds"],
                "converged": r["convergence"]["converged"],
            }
        )
    return pd.DataFrame(rows)


def _dependency_versions() -> dict[str, str]:
    import scipy
    import sklearn

    return {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "numpy": np.__version__, "joblib": joblib.__version__, "pandas": pd.__version__}


def _write_json(path: Path, value: Any) -> None:
    def default(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(type(obj))

    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, default=default)
        file.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentimentTR G09 model optimizasyonu (yalnızca train/validation).")
    parser.parse_args(argv)
    config.configure_local_storage()
    try:
        run_optimization(progress=lambda message: print(message, flush=True))
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as error:
        print(f"G09 başarısız: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
