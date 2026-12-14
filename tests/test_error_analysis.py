import numpy as np
import pandas as pd
import pytest

from sentimenttr import error_analysis as ea


def _frame():
    texts = ["ürün güzel değil", "çok güzel ama pahalı", "süper 😍", "çoook iyi", "cok guzel urun bayildim", "harika"]
    return pd.DataFrame({
        "clean_text": texts, "true": [0, 1, 2, 2, 2, 2], "pred_final": [0, 2, 2, 2, 2, 1],
        "pred_g091_010": [0, 1, 2, 2, 1, 2], "reliability": [0.9, 0.5, 0.95, 0.7, 0.9, 0.4],
        "has_sentiment_conflict": [0, 1, 0, 0, 0, 0], "review_rating": [1, 3, 5, 5, 4, 5],
    })


def test_traits_detect_linguistic_patterns():
    f = ea.add_traits(_frame())
    assert f["has_negation"].tolist()[:2] == [True, False]
    assert f["has_contrast"].tolist()[1] and f["has_emoji"].tolist()[2] and f["has_repeated_chars"].tolist()[3]
    assert f["ascii_only_turkish"].tolist() == [False, False, False, False, True, False]
    assert f["confidence_level"].tolist() == ["Yüksek", "Düşük", "Yüksek", "Orta", "Yüksek", "Düşük"]


def test_single_class_subsets_report_accuracy_only():
    f = ea.add_traits(_frame())
    row = ea.subset_metrics(f, f["review_rating"].eq(5), "5 yıldız", "Yıldız")
    assert row["macro_f1"] is None and row["f1_Olumlu"] is None and row["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    overall = ea.subset_metrics(f, pd.Series(True, index=f.index), "Tüm", "Genel")
    assert overall["macro_f1_defined_over"] == 3


def test_error_categories_cover_all_errors():
    f = ea.add_traits(_frame())
    cats = ea.error_categories(f)
    assert cats["total_errors"] == 2
    assert sum(v["n"] for v in cats["categories"].values()) == 2
    assert "insan etiketlemesi yapılmamıştır" in cats["note"]


def test_occlusion_uses_probability_drop(tmp_path):
    pytest.importorskip("torch")
    from sentimenttr.explain import occlusion_importance
    from sentimenttr.transformer_integration import TransformerSentimentModel
    from tests.test_transformer_integration import _tiny_bert

    _tiny_bert(tmp_path / "b")
    model = TransformerSentimentModel(tmp_path / "b", threads=1)
    out = occlusion_importance(model, "harika ürün çok güzel")
    assert out["target"] in ("Olumsuz", "Nötr", "Olumlu") and len(out["words"]) == 4
    assert all(np.isfinite(w["importance"]) for w in out["words"])
    assert occlusion_importance(model, "")["words"] == []
