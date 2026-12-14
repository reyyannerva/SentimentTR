import hashlib
import json
import pickle
import sqlite3

import numpy as np
import pytest
from scipy import sparse

from sentimenttr.advanced import fuse_oof, load_analysis_frame, run_g091
from sentimenttr.evaluation import CLASS_ORDER
from sentimenttr.features import build_vectorizer
from sentimenttr.inference import SentimentModel
from sentimenttr.models import (
    CumulativeOrdinalClassifier,
    FiveStarClassifier,
    HierarchicalClassifier,
    ScoreFusionModel,
    binary_sample_weights,
    decision_scores,
    make_estimator,
)
from sentimenttr.optimization import run_optimization
from sentimenttr.semantic import EmbeddingScaler, HybridVectorizer, SemanticEncoder
from sentimenttr.training import run_experiments
from tests.test_training import TEST_SECRET, _make_db

TEXTS = ["çok güzel ürün", "berbat kötü ürün", "idare eder normal", "harika güzel", "rezalet kötü", "orta idare eder"] * 4
LABELS = np.array(["Olumlu", "Olumsuz", "Nötr", "Olumlu", "Olumsuz", "Nötr"] * 4)
STARS = np.array([5, 1, 3, 4, 2, 3] * 4)


class FakeEncoder:
    """Deterministik, küçük boyutlu sahte kodlayıcı (gerçek model indirmeden test için)."""

    model_id = "fake/encoder"
    dimension = 16

    def encode(self, texts):
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.split():
                out[i, int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def describe(self):
        return {"model_id": self.model_id, "dimension": self.dimension}


def _x():
    return build_vectorizer("char").fit_transform(TEXTS)


@pytest.mark.parametrize("cls", [CumulativeOrdinalClassifier, HierarchicalClassifier])
def test_ordinal_and_hierarchical_produce_valid_ordered_probabilities(cls):
    model = cls(C=1.0, class_weight_power=0.5).fit(_x(), LABELS)
    proba = model.predict_proba(_x())
    assert proba.shape == (len(TEXTS), 3)
    assert np.all(proba >= -1e-12) and np.allclose(proba.sum(axis=1), 1.0)
    assert list(model.classes_) == list(CLASS_ORDER)
    assert (model.predict(_x()) == LABELS).mean() > 0.8
    if cls is CumulativeOrdinalClassifier:
        assert 0.0 <= model.inconsistency_rate(_x()) <= 1.0


def test_ordinal_clips_inconsistent_boundaries():
    model = CumulativeOrdinalClassifier().fit(_x(), LABELS)
    model.boundary_probabilities = lambda x: (np.array([0.3]), np.array([0.8]))
    proba = model.predict_proba(None)
    assert np.allclose(proba, [[0.7, 0.0, 0.3]])


def test_five_star_aggregates_ratings_into_three_classes():
    model = FiveStarClassifier(C=10.0, class_weight_power=0.0).fit(_x(), STARS)
    proba = model.predict_proba(_x())
    stars = model.star_model_.predict_proba(_x())
    order = list(model.star_model_.classes_)
    assert np.allclose(proba[:, 0], stars[:, order.index(1)] + stars[:, order.index(2)])
    assert np.allclose(proba[:, 1], stars[:, order.index(3)])
    assert (model.predict(_x()) == LABELS).mean() > 0.8
    with pytest.raises(ValueError):
        FiveStarClassifier().fit(_x(), np.where(STARS == 3, 4, STARS))


def test_binary_weights_and_estimator_families():
    w = binary_sample_weights(np.array([True, False, False, False]), 1.0)
    assert w[0] == pytest.approx(2.0) and w[1] == pytest.approx(4 / 6)
    assert binary_sample_weights(np.array([True, False]), 0.0) is None
    assert isinstance(make_estimator({"family": "ordinal", "C": 1.0}, LABELS), CumulativeOrdinalClassifier)


def test_score_fusion_slices_blocks_and_weight_zero_equals_lexical():
    x_lex = _x()
    emb = EmbeddingScaler().fit(FakeEncoder().encode(TEXTS))
    x_sem = emb.transform(FakeEncoder().encode(TEXTS))
    lexical = make_estimator({"family": "svc", "C": 1.0}, LABELS).fit(x_lex, LABELS)
    semantic = make_estimator({"family": "lr", "C": 1.0}, LABELS).fit(x_sem, LABELS)
    x = sparse.hstack([x_lex, x_sem], format="csr")
    stats = {"lexical": (0.0, 1.0), "semantic": (0.0, 1.0)}
    fused = ScoreFusionModel(lexical, semantic, x_lex.shape[1], 0.0, stats)
    assert np.allclose(fused.decision_function(x), decision_scores(lexical, x_lex))
    assert list(fused.predict(x)) == list(lexical.predict(x_lex))


def test_fusion_weight_selected_only_from_oof_and_deterministic():
    rng = np.random.default_rng(0)
    y = np.array(LABELS)
    good = np.eye(3)[[CLASS_ORDER.index(v) for v in y]] * 3
    noise = rng.normal(size=good.shape)
    folds = [np.arange(0, 12), np.arange(12, 24)]
    lexical = {"oof": noise, "fold_indices": folds, "fit_stats": [(0, 1), (0, 1)]}
    semantic = {"oof": good, "fold_indices": folds, "fit_stats": [(0, 1), (0, 1)]}
    w1, cv1 = fuse_oof(lexical, semantic, y)
    w2, _ = fuse_oof(lexical, semantic, y)
    assert w1 == w2 and w1 >= 0.5 and cv1["macro_f1_mean"] == 1.0


def test_embedding_scaler_and_hybrid_vectorizer_without_pickling_model():
    encoder = FakeEncoder()
    scaler = EmbeddingScaler().fit(encoder.encode(TEXTS[:12]))
    lexical_vec = build_vectorizer("word").fit(TEXTS)
    from sentimenttr.features import CombinedVectorizer

    hybrid = HybridVectorizer(CombinedVectorizer([("word", lexical_vec, 1.0)]), encoder, scaler, 0.5)
    x = hybrid.transform(TEXTS[:3])
    assert x.shape == (3, len(lexical_vec.vocabulary_) + 16) and sparse.isspmatrix_csr(x)
    real = SemanticEncoder()
    real._model = object()
    assert pickle.loads(pickle.dumps(real))._model is None


def _db_with_ratings(path):
    fingerprint = _make_db(path)
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE silver_reviews ADD COLUMN review_rating INTEGER")
        connection.execute("ALTER TABLE silver_reviews ADD COLUMN has_sentiment_conflict INTEGER DEFAULT 0")
        connection.execute(
            "UPDATE silver_reviews SET review_rating = CASE sentiment_label "
            "WHEN 'Olumlu' THEN 4 + (source_row_id % 2) WHEN 'Olumsuz' THEN 1 + (source_row_id % 2) ELSE 3 END"
        )
        connection.execute("DROP VIEW gold_model_ready")
        connection.execute(
            "CREATE VIEW gold_model_ready AS SELECT review_id, source_row_id, clean_text, sentiment_label, split, "
            "text_group_id, review_rating, has_sentiment_conflict FROM silver_reviews"
        )
    return fingerprint


def test_analysis_frame_excludes_test_and_checks_star_mapping(tmp_path):
    db = tmp_path / "r.db"
    _db_with_ratings(db)
    with sqlite3.connect(db) as connection:
        frame = load_analysis_frame(connection)
        assert set(frame["split"]) == {"train", "validation"}
        connection.execute("UPDATE silver_reviews SET review_rating = 5 WHERE sentiment_label = 'Nötr' AND split = 'train'")
        with pytest.raises(RuntimeError, match="eşlemesi"):
            load_analysis_frame(connection)


def test_end_to_end_g091_smoke_with_fake_encoder(tmp_path):
    db = tmp_path / "r.db"
    fingerprint = _db_with_ratings(db)
    kwargs = dict(database_path=db, metrics_dir=tmp_path / "metrics", expected_fingerprint=fingerprint, progress=lambda _m: None)
    run_experiments(artifacts_dir=tmp_path / "models", **kwargs)
    run_optimization(g08_artifacts=tmp_path / "models", output_dir=tmp_path / "g09", budget="smoke", **kwargs)
    encoder = FakeEncoder()
    report = run_g091(
        g09_bundle=tmp_path / "g09" / "sentimenttr_model.joblib", output_dir=tmp_path / "g091",
        embedding_provider=lambda name, ids, texts: encoder.encode(texts), encoder=encoder, budget="smoke", **kwargs,
    )
    assert report["test_partition_accessed"] is False
    families = {r["classifier"]["family"] for r in report["experiments"]}
    assert {"ordinal", "hierarchical", "fivestar", "mlp", "score_fusion"} <= families
    assert report["learning_curves"] and all(len(c["points"]) == 4 for c in report["learning_curves"])
    assert all(len(v["folds"]) == 3 for v in report["cross_validation"].values())
    model = SentimentModel.load(tmp_path / "g091" / "sentimenttr_model.joblib")
    out = model.predict(["harika ürün çok güzel", "", None])
    assert out[0]["label"] in CLASS_ORDER and [o["valid"] for o in out[1:]] == [False, False]
    assert TEST_SECRET not in json.dumps(report, ensure_ascii=False)


def test_storage_boot_redirects_writable_paths_into_project():
    import os
    import tempfile

    from sentimenttr import storage_boot

    paths = storage_boot.apply()
    root = str(storage_boot.PROJECT_ROOT)
    for key in ("TMP", "TEMP", "HF_HOME", "TORCH_HOME", "PIP_CACHE_DIR", "JOBLIB_TEMP_FOLDER"):
        assert paths[key].startswith(root) and os.environ[key] == paths[key]
    assert tempfile.gettempdir().startswith(root)
