import numpy as np
import pytest
from scipy import sparse

from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.features import build_vectorizer, fit_representation, prepare_inference_texts

TRAIN = ["çok güzel ürün !", "hiç beğenmedim değil iyi", "fena değil 5 yıldız", "güzel güzel 😍", "kötü ürün"]
VALIDATION = ["tamamen yeni kelime xyz", "güzel ürün"]


@pytest.mark.parametrize("representation", ["word", "char"])
def test_vectorizer_fits_on_train_only_and_stays_sparse(representation):
    vectorizer, x_train, x_validation, stats = fit_representation(representation, TRAIN, VALIDATION)
    reference = build_vectorizer(representation).fit(TRAIN)
    assert vectorizer.vocabulary_ == reference.vocabulary_
    assert "xyz" not in vectorizer.vocabulary_
    assert sparse.issparse(x_train) and sparse.issparse(x_validation)
    assert x_train.shape[1] == x_validation.shape[1] == stats["vocabulary_size"]
    assert x_train.dtype == np.float32
    assert stats["validation_matrix"]["shape"] == [2, stats["vocabulary_size"]]


def test_word_tokens_keep_turkish_punctuation_emoji_and_numbers():
    vectorizer, *_ = fit_representation("word", TRAIN * 2, VALIDATION)  # min_df=2
    for token in ("güzel", "!", "😍", "5", "değil", "fena değil"):
        assert token in vectorizer.vocabulary_
    assert vectorizer.lowercase is False


def test_inference_uses_g04_preprocessing():
    assert prepare_inference_texts(["  ÇOK GÜZEL  IŞIK  "]) == ["çok güzel ışık"]


def test_metrics_use_fixed_class_order():
    y_true = ["Olumsuz", "Nötr", "Olumlu", "Olumlu"]
    y_pred = ["Olumsuz", "Olumlu", "Olumlu", "Nötr"]
    result = evaluate_predictions(y_true, y_pred)
    assert result["confusion_matrix"]["labels"] == list(CLASS_ORDER)
    assert result["confusion_matrix"]["values"] == [[1, 0, 0], [0, 0, 1], [0, 1, 1]]
    assert result["accuracy"] == 0.5
    assert result["per_class"]["Olumsuz"]["f1"] == 1.0
    assert result["per_class"]["Nötr"]["f1"] == 0.0
    assert result["macro_f1"] == pytest.approx((1.0 + 0.0 + 0.5) / 3, abs=1e-6)
    with pytest.raises(ValueError):
        evaluate_predictions(["Olumlu"], ["Pozitif"])
