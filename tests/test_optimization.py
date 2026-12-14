import json

import numpy as np
import pytest
from scipy import sparse

from sentimenttr.evaluation import CLASS_ORDER
from sentimenttr.features import CombinedVectorizer, build_vectorizer
from sentimenttr.inference import SentimentModel
from sentimenttr.models import (
    NBSVMClassifier,
    balanced_class_weights,
    decision_scores,
    make_estimator,
    predict_from_scores,
)
from sentimenttr.optimization import fast_macro_f1, label_index, run_optimization, select_best, select_offsets
from sentimenttr.training import run_experiments
from tests.test_training import TEST_SECRET, _make_db

TEXTS = ["çok güzel ürün", "çok kötü ürün", "idare eder ürün", "güzel güzel", "kötü kötü", "idare eder"]
LABELS = ["Olumlu", "Olumsuz", "Nötr", "Olumlu", "Olumsuz", "Nötr"]


def test_combined_vectorizer_order_weights_and_sparsity():
    word = build_vectorizer("word").fit(TEXTS)
    char = build_vectorizer("char").fit(TEXTS)
    combined = CombinedVectorizer([("word", word, 1.0), ("char", char, 0.5)])
    x = combined.transform(TEXTS[:2])
    assert sparse.isspmatrix_csr(x) and x.dtype == np.float32
    assert x.shape == (2, len(word.vocabulary_) + len(char.vocabulary_))
    width = len(word.vocabulary_)
    assert np.allclose(x[:, :width].toarray(), word.transform(TEXTS[:2]).toarray())
    assert np.allclose(x[:, width:].toarray(), 0.5 * char.transform(TEXTS[:2]).toarray())
    assert combined.describe()[1] == {"representation": "char", "weight": 0.5, "features": len(char.vocabulary_)}


def test_class_weight_powers_follow_training_frequencies():
    y = np.array(["Olumlu"] * 8 + ["Nötr"] * 1 + ["Olumsuz"] * 1)
    assert balanced_class_weights(y, 0.0) is None
    full = balanced_class_weights(y, 1.0)
    half = balanced_class_weights(y, 0.5)
    assert full["Nötr"] == pytest.approx(10 / 3)
    assert full["Olumlu"] == pytest.approx(10 / 24)
    assert half["Nötr"] == pytest.approx((10 / 3) ** 0.5, rel=1e-5)
    with pytest.raises(ValueError):
        balanced_class_weights(np.array(["Olumlu", "Nötr"]), 1.0)


@pytest.mark.parametrize("family", ["lr", "svc", "nbsvm", "cnb"])
def test_decision_scores_use_fixed_class_order(family):
    x = build_vectorizer("char").fit_transform(TEXTS * 3)
    y = np.array(LABELS * 3)
    spec = {"family": family, "C": 1.0, "class_weight_power": 0.5, "alpha": 0.5}
    model = make_estimator(spec, y).fit(x, y)
    scores = decision_scores(model, x)
    assert scores.shape == (len(y), 3)
    assert list(predict_from_scores(scores)) == list(model.predict(x))
    if family == "nbsvm":
        assert isinstance(model, NBSVMClassifier)


def test_offsets_shift_decisions_and_selection_is_deterministic():
    scores = np.array([[0.0, 0.0, 1.0], [0.0, 0.9, 1.0], [1.0, 0.0, 0.5]])
    assert list(predict_from_scores(scores, {"Nötr": 0.2})) == ["Olumlu", "Nötr", "Olumsuz"]
    y = ["Olumlu", "Nötr", "Olumsuz"]
    first = select_offsets(scores, y)
    assert first == select_offsets(scores, y)
    assert first[1] == pytest.approx(1.0)
    assert fast_macro_f1(label_index(y), label_index(y)) == 1.0


def test_selection_policy_breaks_ties_by_minority_f1():
    def record(cid, macro, neu, neg, gap=0.1):
        return {
            "candidate_id": cid,
            "validation": {"macro_f1": macro, "per_class": {"Nötr": {"f1": neu}, "Olumsuz": {"f1": neg}}},
            "generalization_gap": {"macro_f1": gap},
            "validation_inference_seconds": 0.1,
        }

    records = [record("a", 0.650, 0.30, 0.60), record("b", 0.648, 0.35, 0.62), record("c", 0.600, 0.5, 0.7)]
    assert select_best(records)["candidate_id"] == "b"
    assert select_best(list(reversed(records)))["candidate_id"] == "b"
    assert select_best([record("a", 0.70, 0.3, 0.6), record("b", 0.64, 0.4, 0.7)])["candidate_id"] == "a"


def test_end_to_end_smoke_bundle_inference_and_test_isolation(tmp_path):
    db = tmp_path / "ok.db"
    fingerprint = _make_db(db)
    run_experiments(
        database_path=db, artifacts_dir=tmp_path / "models", metrics_dir=tmp_path / "metrics",
        expected_fingerprint=fingerprint, progress=lambda _m: None,
    )
    result = run_optimization(
        database_path=db, g08_artifacts=tmp_path / "models", output_dir=tmp_path / "g09",
        metrics_dir=tmp_path / "metrics", expected_fingerprint=fingerprint, budget="smoke",
        progress=lambda _m: None,
    )
    report, selected = result["report"], result["selected"]
    assert report["test_partition_accessed"] is False
    assert report["candidate_count"]["g09_trained_or_evaluated"] > 10
    assert all(len(cv["folds"]) == 3 for cv in report["cross_validation"])
    assert selected["frozen"] is True

    model = SentimentModel.load(tmp_path / "g09" / "sentimenttr_model.joblib")
    outputs = model.predict(["HARİKA ürün, çok güzel", "", "   ", None, "zzzz qqqq"])
    assert outputs[0]["valid"] and outputs[0]["label"] in CLASS_ORDER
    assert list(outputs[0]["decision_scores"]) == list(CLASS_ORDER)
    assert [o["valid"] for o in outputs[1:4]] == [False, False, False]
    assert outputs[4]["known_feature_count"] == 0 and outputs[4]["confidence_level"] == "Düşük"

    serialized = json.dumps(report, ensure_ascii=False) + json.dumps(selected, ensure_ascii=False)
    assert TEST_SECRET not in serialized


def test_optimization_rejects_mismatched_split(tmp_path):
    db = tmp_path / "ok.db"
    _make_db(db)
    with pytest.raises(ValueError, match="fingerprint"):
        run_optimization(database_path=db, expected_fingerprint="0" * 64, budget="smoke", progress=lambda _m: None)
