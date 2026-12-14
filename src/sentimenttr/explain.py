"""Hafif, modele özgü açıklamalar.

* Transformer (G092-T02): kelime çıkarma (occlusion) duyarlılığı. Her kelime metinden çıkarıldığında
  tahmin edilen sınıfın olasılığındaki değişim ölçülür. Bu bir duyarlılık ölçüsüdür, nedensel kanıt değildir;
  dikkat (attention) ağırlıkları kullanılmaz.
* Doğrusal sözcüksel model (G091-010): Lojistik Regresyon üyesinin kelime bloğundaki katsayı × TF-IDF katkıları.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sentimenttr.evaluation import CLASS_ORDER

MAX_OCCLUSION_WORDS = 60


def occlusion_importance(model, text: str, target: int | None = None, batch_size: int = 32) -> dict[str, Any]:
    """``model``: TransformerSentimentModel; ``text``: ön işlenmiş (clean + maskeli) metin."""
    from sentimenttr.transformer_integration import softmax

    words = text.split()
    if not words:
        return {"words": [], "target": None, "base_probability": None}
    words = words[:MAX_OCCLUSION_WORDS]
    variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) or "." for i in range(len(words))]
    logits = model.logits(variants, batch_size=batch_size)
    if getattr(model, "calibration", None) is not None:  # arayüzde gösterilen (kalibre) olasılıklarla tutarlı
        from sentimenttr.calibration import apply_calibration

        proba = apply_calibration(logits, model.calibration)
    else:
        proba = softmax(logits)
    target = int(proba[0].argmax()) if target is None else target
    deltas = proba[0, target] - proba[1:, target]
    return {
        "target": CLASS_ORDER[target],
        "base_probability": round(float(proba[0, target]), 4),
        "words": [{"word": w, "importance": round(float(d), 4)} for w, d in zip(words, deltas)],
    }


def lexical_word_weights(bundle) -> dict[str, list[tuple[str, float]]]:
    """G091-010 paketindeki LR üyesinin kelime bloğu katsayıları (sınıf başına)."""
    lr = next(m for m in bundle.classifier.members if hasattr(m, "coef_") and m.coef_.shape[0] == 3)
    name, vectorizer, weight = bundle.vectorizer.blocks[0]
    vocab = vectorizer.get_feature_names_out()
    order = [list(lr.classes_).index(c) for c in CLASS_ORDER]
    coef = lr.coef_[order][:, : len(vocab)] * weight
    return {"block": name, "vocab": vocab, "coef": coef}


def lexical_contributions(bundle, clean_text: str, top: int = 8) -> dict[str, Any]:
    """Tek bir metin için kelime bloğundaki katkılar (katsayı × TF-IDF), tahmin edilen sınıfa göre."""
    weights = lexical_word_weights(bundle)
    _, vectorizer, _ = bundle.vectorizer.blocks[0]
    row = vectorizer.transform([clean_text])
    scores = bundle.classifier.decision_function(bundle.vectorizer.transform([clean_text]))[0]
    target = int(np.argmax(scores))
    idx = row.indices
    contrib = weights["coef"][target, idx] * row.data
    ranked = sorted(zip(weights["vocab"][idx], contrib), key=lambda t: -abs(t[1]))[:top]
    return {"target": CLASS_ORDER[target], "contributions": [{"feature": f, "contribution": round(float(c), 4)} for f, c in ranked]}
