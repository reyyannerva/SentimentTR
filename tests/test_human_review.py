"""G19 insan inceleme iş akışı: kayıt, düzeltme, doğrulama, kör görünüm ve analiz (sentetik kuyrukla)."""

import pandas as pd
import pytest

from sentimenttr import human_review as hr


def _queue():
    return pd.DataFrame({
        "sira": [1, 2, 3, 4],
        "kayit_no": [10, 11, 12, 13],
        "metin": ["a", "b", "c", "d"],
        "yildiz": [5, 1, 3, 4],
        "yildiz_etiketi": ["Olumlu", "Olumsuz", "Nötr", "Olumlu"],
        "model_tahmini": ["Olumsuz", "Olumlu", "Nötr", "Nötr"],
        "guvenilirlik": [0.9, 0.8, 0.5, 0.6],
        "otomatik_kategori": ["A", "A", "B", "B"],
        "review_id": ["r10", "r11", "r12", "r13"],
        "eslesen_ozdes_kayit": [1, 1, 1, 2],
    })


def test_blind_view_hides_rating_prediction_and_category():
    view = hr.blind_view(_queue())
    assert not set(hr.HIDDEN_COLUMNS) & set(view.columns)
    assert {"metin", "review_id", "kayit_no"} <= set(view.columns)


def test_save_correct_and_no_duplicates(tmp_path):
    q, path = _queue(), tmp_path / "insan_etiketleri_x.csv"
    hr.save_annotation(path, q, 10, "Olumsuz", False, "", "x")
    frame = hr.save_annotation(path, q, 10, "Nötr", True, "düzeltildi", "x")
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["insan_etiketi"] == "Nötr" and int(row["karisik_duygu"]) == 1 and int(row["duzeltme_sayisi"]) == 1
    assert row["review_id"] == "r10"
    with pytest.raises(hr.ReviewError):
        hr.save_annotation(path, q, 10, "Harika", False, "", "x")
    with pytest.raises(hr.ReviewError):
        hr.save_annotation(path, q, 99, "Olumlu", False, "", "x")


def test_validation_rejects_mismatched_review_id_and_duplicates():
    q = _queue()
    bad = pd.DataFrame([{c: "" for c in hr.ANNOTATION_COLUMNS} | {"kayit_no": 10, "review_id": "yanlis", "insan_etiketi": "Olumlu"}])
    with pytest.raises(hr.ReviewError):
        hr.validate_annotations(bad, q)
    dup = pd.concat([bad.assign(review_id="r10")] * 2)
    with pytest.raises(hr.ReviewError):
        hr.validate_annotations(dup, q)


def test_annotator_name_is_sanitized():
    assert hr.annotation_path("Ali/../x").name == "insan_etiketleri_alix.csv"
    with pytest.raises(hr.ReviewError):
        hr.annotation_path("///")


def test_analysis_counts_and_outcomes(tmp_path):
    q, path = _queue(), tmp_path / "insan_etiketleri_x.csv"
    hr.save_annotation(path, q, 10, "Olumlu", False, "", "x")    # yıldız doğru, model hatalı
    hr.save_annotation(path, q, 11, "Olumlu", False, "", "x")    # model doğru, yıldız şüpheli
    hr.save_annotation(path, q, 12, "Nötr", True, "", "x")       # üçü uyumlu
    hr.save_annotation(path, q, 13, "Belirsiz", False, "", "x")
    report = hr.analyze(q, {"x": hr.load_annotations(path)})
    assert report["complete"] and report["annotated"] == 4
    assert report["outcome_counts"] == {"Yıldız etiketi doğru, model hatalı": 1, "Model doğru, yıldız etiketi şüpheli": 1,
                                        "Üçü uyumlu": 1, "Belirsiz": 1}
    assert report["human_vs_star_label"]["agreement_excluding_ambiguous"] == pytest.approx(2 / 3, abs=1e-4)
    assert report["mixed_sentiment_flagged"] == 1
    assert any("genellenemez" in s for s in report["limitations"])


def test_inter_annotator_agreement(tmp_path):
    q = _queue()
    a, b = tmp_path / "insan_etiketleri_a.csv", tmp_path / "insan_etiketleri_b.csv"
    for no, (la, lb) in zip([10, 11, 12], [("Olumlu", "Olumlu"), ("Olumsuz", "Olumsuz"), ("Nötr", "Olumlu")]):
        hr.save_annotation(a, q, no, la, False, "", "a")
        hr.save_annotation(b, q, no, lb, False, "", "b")
    report = hr.analyze(q, {"a": hr.load_annotations(a), "b": hr.load_annotations(b)})
    assert report["inter_annotator"]["n"] == 3
    assert report["inter_annotator"]["agreement"] == pytest.approx(2 / 3, abs=1e-4)
