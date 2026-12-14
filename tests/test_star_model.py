"""G22 deneysel yıldız modeli: gösterim ölçütü, özet hesapları, bütünlük doğrulaması."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sentimenttr import star_model
from sentimenttr.app import services


def _metrics(qwk: float, f1_1: float, f1_5: float) -> dict:
    return {"qwk": qwk, "per_star": {"1": {"f1": f1_1}, "5": {"f1": f1_5}}}


def test_criteria_require_all_three_checks():
    assert star_model.meets_criteria(_metrics(0.7, 0.6, 0.9))["passed"]
    assert not star_model.meets_criteria(_metrics(0.59, 0.6, 0.9))["passed"]
    assert not star_model.meets_criteria(_metrics(0.7, 0.49, 0.9))["passed"]
    assert not star_model.meets_criteria(_metrics(0.7, 0.6, 0.49))["passed"]


def test_summary_distinguishes_most_likely_and_expected_star():
    proba = np.array([[0.05, 0.05, 0.1, 0.4, 0.4]])
    out = star_model.summarize(proba)[0]
    assert out["most_likely_star"] == 4  # eşitlikte ilk en yüksek
    assert out["expected_star"] == pytest.approx(4.05)
    assert out["grouped_class"] == "Olumlu"
    assert sum(out["star_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_grouping_uses_star_probabilities_not_three_class_head():
    out = star_model.summarize(np.array([[0.3, 0.3, 0.4, 0.0, 0.0]]))[0]
    assert out["most_likely_star"] == 3
    assert out["grouped_class"] == "Olumsuz"  # 1★+2★ = 0,6 > 3★ = 0,4


def test_shipped_manifest_is_validation_only_and_passes_protocol():
    manifest = star_model.load_manifest()
    assert manifest is not None
    assert manifest["test_partition_accessed"] is False
    assert manifest["weights_format"] == "safetensors"
    assert manifest["probabilities_calibrated"] is False
    assert len(manifest["model_sha256"]) == 64
    v = manifest["validation"]
    assert manifest["display_criteria"]["passed"] == (
        v["qwk"] >= 0.60 and v["per_star_f1"]["1"] >= 0.50 and v["per_star_f1"]["5"] >= 0.50)


def test_loader_refuses_hash_mismatch(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / star_model.WEIGHTS).write_bytes(b"not the pinned weights")
    manifest = dict(star_model.load_manifest())
    with pytest.raises(star_model.StarModelError, match="SHA-256"):
        star_model.StarModel(tmp_path, manifest=manifest)


def test_loader_refuses_model_that_fails_display_criteria(tmp_path):
    manifest = json.loads(json.dumps(star_model.load_manifest()))
    manifest["display_criteria"]["passed"] = False
    with pytest.raises(star_model.StarModelError, match="ölçüt"):
        star_model.StarModel(tmp_path, manifest=manifest)


def test_loader_refuses_missing_weights(tmp_path):
    with pytest.raises(star_model.StarModelError, match="bulunamadı"):
        star_model.StarModel(tmp_path, manifest=star_model.load_manifest())


def test_star_head_agreement_shows_disagreement():
    assert services.star_head_agreement("Olumlu", {"most_likely_star": 5}) == "Uyumlu"
    assert services.star_head_agreement("Olumlu", {"most_likely_star": 3}) == "Uyumsuz"
    assert services.star_head_agreement("Olumsuz", {"most_likely_star": 5}) == "Ters yön"


@pytest.mark.skipif(not star_model.available(), reason="Yerel G21-MT ağırlıkları yok (Git'te tutulmaz).")
def test_real_star_model_predicts_extremes():
    model = star_model.StarModel()
    neg, pos = model.predict(["Berbat bir ürün, iki günde yırtıldı, param çöpe gitti.",
                              "Harika bir ürün, kumaşı çok kaliteli, herkese tavsiye ederim."])
    assert neg["most_likely_star"] <= 2
    assert pos["most_likely_star"] >= 4
