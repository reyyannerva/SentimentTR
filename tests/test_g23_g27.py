"""G23 (girdi kalitesi, kalibrasyon) ve G27 (artefakt güveni) birim testleri. Gerçek veri veya model gerektirmez."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sentimenttr import calibration as cal
from sentimenttr import input_quality as iq
from sentimenttr import model_registry as mr
from sentimenttr.app import services

LEXICON = frozenset({"ürün", "güzel", "kargo", "geldi", "çok", "kalite", "iyi", "kötü", "berbat", "süper", "mükemmel"})


# --------------------------------------------------------------------------- girdi kalitesi
@pytest.mark.parametrize("text", ["", "   ", "12345", "...!!!", None])
def test_invalid_inputs_are_rejected(text):
    assert iq.assess(text, LEXICON)["status"] == "invalid"


def test_overlong_input_is_rejected():
    assert iq.assess("iyi " * 2000, LEXICON)["status"] == "invalid"


@pytest.mark.parametrize("text", ["İyi", "Berbat!", "cok guzel urun", "mükemmmeeel", "Kargo geldi ama kalite kötü"])
def test_short_misspelled_and_folded_reviews_are_accepted(text):
    assert iq.assess(text, LEXICON)["status"] == "ok"


def test_random_characters_are_unsupported_and_emoji_only_is_warning():
    assert iq.assess("asdfgh qwrtzx", LEXICON)["status"] == "unsupported"
    emoji = iq.assess("👎👎", LEXICON)
    assert emoji["status"] == "warning" and emoji.get("emoji_only")


def test_missing_lexicon_never_rejects_real_text():
    assert iq.assess("tamamen bilinmeyen kelimeler", None)["status"] == "ok"


# --------------------------------------------------------------------------- kalibrasyon
def test_temperature_scaling_preserves_argmax_and_rows_sum_to_one():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 3)) * 3
    proba = cal.apply_calibration(logits, {"method": "temperature", "temperature": 1.7})
    assert np.allclose(proba.sum(1), 1) and (proba.argmax(1) == logits.argmax(1)).all()
    assert proba.max(1).min() > 0  # sıfır güven üretilemez (G16 bulgusu)


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    true_logits = rng.normal(size=(4000, 3)) * 2
    y = np.array([rng.choice(3, p=p) for p in cal.softmax(true_logits)])
    temperature = cal.fit_temperature(true_logits * 2.0, y)  # 2 kat aşırı güvenli logitler
    assert 1.6 < temperature < 2.5


def test_levels_follow_thresholds_and_metrics_are_sane():
    spec = {"thresholds": {"high": 0.95, "medium": 0.86}}
    assert [cal.level_of(c, spec) for c in (0.97, 0.9, 0.5)] == ["Yüksek", "Orta", "Düşük"]
    y = np.array([0, 1, 2])
    perfect = np.eye(3)
    assert cal.brier(perfect, y) == pytest.approx(0) and cal.ece(np.ones(3), np.ones(3)) == pytest.approx(0)


def test_shipped_calibration_is_bound_to_model_hash_and_never_tested_on_test():
    spec = cal.load_calibration()
    assert spec is not None and spec["method"] == "temperature" and len(spec["model_sha256"]) == 64
    assert "test" not in spec["fitted_on"].lower() or "değerlendirilmemiştir" in spec["note"]
    registry = json.loads(mr.FROZEN_REGISTRY.read_text(encoding="utf-8"))
    assert spec["model_sha256"] == registry["artifact_sha256"]["model/model.safetensors"]


# --------------------------------------------------------------------------- artefakt güveni
def _bundle(tmp_path, fingerprint=mr.EXPECTED_ASSIGNMENT_FINGERPRINT, test_accessed=False, pickle=False):
    bundle = tmp_path / "paket"
    (bundle / "model").mkdir(parents=True)
    (bundle / "tokenizer").mkdir()
    (bundle / "model" / "model.safetensors").write_bytes(b"agirliklar")
    (bundle / "model" / "config.json").write_text(json.dumps(
        {"architectures": ["BertForSequenceClassification"], "id2label": {"0": "a", "1": "b", "2": "c"}}), encoding="utf-8")
    (bundle / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bundle / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (bundle / "metrics.json").write_text(json.dumps({
        "config": {"max_len": 72}, "validation": {"macro_f1": 0.69},
        "data": {"assignment_fingerprint": fingerprint, "test_partition_accessed": test_accessed}}), encoding="utf-8")
    if pickle:
        (bundle / "model" / "head.pkl").write_bytes(b"x")
    return bundle


def test_register_requires_explicit_trust(tmp_path):
    with pytest.raises(mr.TrustError):
        mr.register(_bundle(tmp_path), "YEREL-1", trust=False, registry_path=tmp_path / "kayit.json")


@pytest.mark.parametrize("kwargs", [{"pickle": True}, {"fingerprint": "0" * 64}, {"test_accessed": True}])
def test_register_refuses_untrusted_bundles(tmp_path, kwargs):
    with pytest.raises(mr.TrustError):
        mr.register(_bundle(tmp_path, **kwargs), "YEREL-1", trust=True, registry_path=tmp_path / "kayit.json")


def test_register_rejects_reserved_id(tmp_path):
    with pytest.raises(mr.TrustError):
        mr.register(_bundle(tmp_path), "G092-T02", trust=True, registry_path=tmp_path / "kayit.json")


def test_registered_bundle_is_verified_and_tampering_is_detected(tmp_path):
    bundle = _bundle(tmp_path)
    entry = mr.register(bundle, "YEREL-1", trust=True, registry_path=tmp_path / "kayit.json")
    assert entry["test_metrics"] is None and entry["max_length"] == 72 and entry["calibration"] is None
    assert mr.load_local_registry(tmp_path / "kayit.json")["models"]["YEREL-1"]["artifact_sha256"]
    assert mr.verify_entry(entry) == bundle.resolve()
    (bundle / "model" / "model.safetensors").write_bytes(b"degistirildi")
    with pytest.raises(mr.TrustError):
        mr.verify_entry(entry)


def test_requested_model_defaults_to_frozen(monkeypatch):
    monkeypatch.delenv("SENTIMENTTR_MODEL", raising=False)
    assert mr.requested_model_id() == "G092-T02"
    monkeypatch.setenv("SENTIMENTTR_MODEL", "YEREL-1")
    assert mr.requested_model_id() == "YEREL-1"


# --------------------------------------------------------------------------- uygulama yardımcıları
@pytest.mark.parametrize("star, expected", [(1, "Olumsuz"), ("2", "Olumsuz"), (3, "Nötr"), ("4,0", "Olumlu"), (5, "Olumlu"),
                                            (0, None), (6, None), ("3.5", None), ("yok", None), (None, None)])
def test_star_to_class_never_invents_ratings(star, expected):
    assert services.star_to_class(star) == expected


def test_rating_text_disagreement_categories():
    assert services.rating_text_disagreement("Olumlu", 5) == "Uyumlu"
    assert services.rating_text_disagreement("Olumsuz", 5) == "Ters yön"
    assert services.rating_text_disagreement("Nötr", 1) == "Uyumsuz"
    assert services.rating_text_disagreement(None, 5) == "" and services.rating_text_disagreement("Olumlu", "x") == ""


def test_wilson_interval_contains_estimate_and_handles_edges():
    lo, hi = services.wilson_interval(0, 20)
    assert lo == 0 and 0 < hi < 0.2  # sıfır gözlemde bile üst sınır sıfır değildir
    lo, hi = services.wilson_interval(30, 100)
    assert lo < 0.3 < hi
    assert services.wilson_interval(0, 0) == (0.0, 1.0)


def test_topic_mentions_count_each_review_once():
    counts = services.topic_mentions(["Kargo geç geldi, kargo firması kötü", "Beden dar geldi", "harika"])
    assert counts["Kargo ve teslimat"] == 1 and counts["Beden ve kalıp"] == 1 and counts["Paketleme"] == 0


def test_results_frame_flags_duplicates_status_and_disagreement():
    source = pd.DataFrame({"yorum": ["Çok iyi", "çok iyi ", "..."], "puan": [1, 5, 3]})
    ok = {"valid": True, "label": "Olumlu", "confidence_level": "Yüksek", "estimated_reliability": 0.97,
          "decision_scores": {"Olumsuz": 0.01, "Nötr": 0.02, "Olumlu": 0.97}, "normalized_entropy": 0.1,
          "message": "", "input_status": "ok"}
    bad = {"valid": False, "label": None, "confidence_level": None, "estimated_reliability": None,
           "decision_scores": None, "message": "Metin harf içermiyor.", "input_status": "invalid"}
    out = services.results_frame(source, "yorum", [ok, ok, bad], True, "Kalibre edilmiş güven", "puan")
    assert out["Dosyada tekrar"].tolist() == [True, True, False]
    assert out["Puan–metin"].tolist() == ["Ters yön", "Uyumlu", ""]
    assert out["Girdi durumu"].tolist() == ["Uygun", "Uygun", "Geçersiz"]
    assert out["Tahmin"].tolist()[-1] == "Geçersiz" and pd.isna(out["Olasılık Olumlu"].iloc[-1])
    assert len(out) == len(source)  # hiçbir satır atlanmaz
