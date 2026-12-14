"""Üretim çıkarım paketi: ön işleme → TF-IDF → sınıflandırıcı → karar kuralı → güven düzeyi.

Uygulama her tahminde TF-IDF fit etmez veya model eğitmez; tek bir kaydedilmiş paket yüklenir.
Gösterilen skorlar olasılık değildir. "Tahmini güvenilirlik", eğitim bölümü içindeki
grup-ayrık çapraz doğrulama tahminlerinden kestirilmiş doğru tahmin oranıdır.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER
from sentimenttr.features import prepare_inference_texts
from sentimenttr.models import LABELS, decision_scores, offset_vector

MODEL_FILENAME = "sentimenttr_model.joblib"
DEFAULT_MODEL_PATH = config.MODELS_DIR / "g09" / MODEL_FILENAME
MAX_INPUT_CHARS = 5000
HIGH_RELIABILITY = 0.85
MEDIUM_RELIABILITY = 0.65


def confidence_level(reliability: float, known_features: int) -> str:
    if known_features == 0:
        return "Düşük"
    if reliability >= HIGH_RELIABILITY:
        return "Yüksek"
    if reliability >= MEDIUM_RELIABILITY:
        return "Orta"
    return "Düşük"


class SentimentModel:
    def __init__(
        self,
        vectorizer: Any,
        classifier: Any,
        offsets: dict[str, float] | None,
        reliability_calibrator: Any | None,
        metadata: dict[str, Any],
    ):
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.offsets = {label: float((offsets or {}).get(label, 0.0)) for label in CLASS_ORDER}
        self.reliability_calibrator = reliability_calibrator
        self.metadata = metadata

    def scores(self, clean_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        x = self.vectorizer.transform(clean_texts)
        adjusted = decision_scores(self.classifier, x) + offset_vector(self.offsets)
        return adjusted, np.asarray(x.getnnz(axis=1)).ravel()

    def predict_labels(self, clean_texts: list[str]) -> np.ndarray:
        adjusted, _ = self.scores(clean_texts)
        return LABELS[np.argmax(adjusted, axis=1)]

    def predict(self, texts: list[object]) -> list[dict[str, Any]]:
        """Ham metinleri tahmin eder; geçersiz girdiler için açık hata mesajı döndürür."""
        results: list[dict[str, Any] | None] = [None] * len(texts)
        valid_indices, valid_texts = [], []
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                results[index] = _invalid("Metin bekleniyordu.")
            elif not text.strip():
                results[index] = _invalid("Metin boş veya yalnızca boşluk içeriyor.")
            elif len(text) > MAX_INPUT_CHARS:
                results[index] = _invalid(f"Metin {MAX_INPUT_CHARS} karakter sınırını aşıyor.")
            else:
                valid_indices.append(index)
                valid_texts.append(text)
        if valid_texts:
            clean = prepare_inference_texts(valid_texts)
            adjusted, known = self.scores(clean)
            order = np.sort(adjusted, axis=1)
            margins = order[:, -1] - order[:, -2]
            reliability = (
                self.reliability_calibrator.predict(margins)
                if self.reliability_calibrator is not None
                else np.full(len(margins), np.nan)
            )
            for row, index in enumerate(valid_indices):
                if not clean[row].strip():
                    results[index] = _invalid("Ön işleme sonrası metin boş kaldı.")
                    continue
                level = confidence_level(float(reliability[row]), int(known[row]))
                results[index] = {
                    "valid": True,
                    "label": str(LABELS[int(np.argmax(adjusted[row]))]),
                    "decision_scores": {label: round(float(adjusted[row, i]), 4) for i, label in enumerate(CLASS_ORDER)},
                    "decision_margin": round(float(margins[row]), 4),
                    "estimated_reliability": None if np.isnan(reliability[row]) else round(float(reliability[row]), 4),
                    "confidence_level": level,
                    "probabilities_calibrated": False,  # hafif model olasılık değil karar marjı üretir
                    "normalized_entropy": None,
                    "known_feature_count": int(known[row]),
                    "message": (
                        "Metindeki ifadelerin hiçbiri modelin sözlüğünde yok; tahmin güvenilir değildir."
                        if known[row] == 0
                        else ""
                    ),
                }
        return results  # type: ignore[return-value]

    def save(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path.stat().st_size

    @staticmethod
    def load(path: Path | None = None) -> "SentimentModel":
        model = joblib.load(path or DEFAULT_MODEL_PATH)
        if not isinstance(model, SentimentModel):
            raise TypeError("Beklenen SentimentTR model paketi değil.")
        return model


def _invalid(message: str) -> dict[str, Any]:
    return {
        "valid": False,
        "label": None,
        "decision_scores": None,
        "decision_margin": None,
        "estimated_reliability": None,
        "confidence_level": None,
        "probabilities_calibrated": False,
        "normalized_entropy": None,
        "known_feature_count": 0,
        "message": message,
    }
