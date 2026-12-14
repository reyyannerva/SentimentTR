"""Sınıflandırma metrikleri (sabit sınıf sırası: Olumsuz, Nötr, Olumlu)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

CLASS_ORDER = ("Olumsuz", "Nötr", "Olumlu")


def evaluate_predictions(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, Any]:
    """Accuracy, Macro/Weighted-F1, sınıf bazlı metrikler ve karışıklık matrisi."""
    labels = list(CLASS_ORDER)
    unknown = set(y_true).union(y_pred).difference(labels)
    if unknown:
        raise ValueError(f"Beklenmeyen sınıf etiketi: {sorted(unknown)}")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 6
        ),
        "macro_precision": round(float(np.mean(precision)), 6),
        "macro_recall": round(float(np.mean(recall)), 6),
        "balanced_accuracy": round(float(np.mean(recall)), 6),
        "per_class": {
            label: {
                "precision": round(float(precision[i]), 6),
                "recall": round(float(recall[i]), 6),
                "f1": round(float(f1[i]), 6),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": {
            "labels": labels,
            "rows": "gerçek sınıf",
            "columns": "tahmin edilen sınıf",
            "values": confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist(),
        },
    }
