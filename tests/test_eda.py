import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from sentimenttr.eda import EDAError, analyze_reviews, normalize_turkish_text, run_eda


def _frame(rows):
    return pd.DataFrame(rows, columns=["product_name", "review_rating", "review_body"])


def test_rating_mapping_class_distribution_and_theoretical_baseline():
    frame = _frame(
        [
            ("P1", "5", "çok iyi ürün"),
            ("P1", "4", "güzel"),
            ("P2", "5", "teşekkür"),
            ("P3", "3", "orta"),
            ("P4", "1", "kötü"),
        ]
    )

    report = analyze_reviews(frame)

    assert report["sentiment_distribution"] == [
        {"sentiment": "Olumsuz", "count": 1, "percentage": 20.0},
        {"sentiment": "Nötr", "count": 1, "percentage": 20.0},
        {"sentiment": "Olumlu", "count": 3, "percentage": 60.0},
    ]
    baseline = report["class_imbalance"]["theoretical_raw_distribution_baseline"]
    assert baseline["accuracy"] == 0.6
    assert baseline["macro_f1"] == 0.25
    assert baseline["trained_model_result"] is False
    assert report["dataset"]["labels_are_rating_derived_not_human_annotated"] is True


def test_review_length_and_product_count_summaries():
    frame = _frame(
        [
            ("P1", "5", "iki güzel sözcük"),
            ("P1", "3", "kısa"),
            ("P2", "1", "çok kötü ürün"),
        ]
    )

    report = analyze_reviews(frame)

    assert report["review_length"]["characters"]["minimum"] == 4
    assert report["review_length"]["characters"]["maximum"] == 16
    assert report["review_length"]["whitespace_based_words"]["minimum"] == 1
    assert report["review_length"]["whitespace_based_words"]["maximum"] == 3
    assert report["products"]["unique_product_count"] == 2
    assert report["products"]["review_count_per_product"]["median"] == 1.5


def test_turkish_diagnostic_normalization_is_nfc_and_non_destructive():
    assert normalize_turkish_text(" IŞIK\tİYİ  ") == "ışık iyi"
    assert normalize_turkish_text("cafe\u0301") == "café"
    assert normalize_turkish_text(" \t ") == ""
    report = analyze_reviews(_frame([("P", "5", "bir ürün ve çok güzel")]))
    common_terms = report["linguistic_heuristics"]["fixed_common_turkish_term_occurrences"]
    assert common_terms["bir"] == 1
    assert common_terms["ürün"] == 1
    assert report["linguistic_heuristics"][
        "common_term_counts_are_unconditioned_and_not_used_for_feature_selection"
    ] is True


def test_duplicate_definitions_distinguish_cross_product_and_within_product():
    frame = _frame(
        [
            ("P1", "4", "same"),
            ("P1", "4", "same"),
            ("P1", "5", "same"),
            ("P2", "2", "same"),
            ("P1", "3", " same "),
        ]
    )

    definitions = {item["definition"][0]: item for item in analyze_reviews(frame)["duplicate_definitions"]}

    assert definitions["A"]["group_count"] == 1
    assert definitions["A"]["affected_rows"] == 2
    assert definitions["A"]["redundant_rows_beyond_first"] == 1
    assert definitions["B"]["group_count"] == 1
    assert definitions["B"]["affected_rows"] == 4
    assert definitions["B"]["groups_with_different_ratings"] == 1
    assert definitions["B"]["groups_with_conflicting_sentiment"] == 1
    assert definitions["C"]["group_count"] == 1
    assert definitions["C"]["affected_rows"] == 3
    assert definitions["C"]["groups_with_different_ratings"] == 1
    assert definitions["C"]["groups_with_conflicting_sentiment"] == 0
    assert definitions["D"]["affected_rows"] == 5
    assert definitions["E"]["affected_rows"] == 4


def test_exact_duplicate_definition_uses_all_original_columns():
    frame = pd.DataFrame(
        [
            ("P", "5", "aynı metin", "kaynak-a"),
            ("P", "5", "aynı metin", "kaynak-a"),
            ("P", "5", "aynı metin", "kaynak-b"),
        ],
        columns=["product_name", "review_rating", "review_body", "extra_source_column"],
    )

    report = analyze_reviews(frame)
    exact_rows = report["duplicate_definitions"][0]
    raw_texts = report["duplicate_definitions"][1]

    assert exact_rows["group_count"] == 1
    assert exact_rows["affected_rows"] == 2
    assert raw_texts["group_count"] == 1
    assert raw_texts["affected_rows"] == 3


def test_different_ratings_in_same_sentiment_are_not_sentiment_conflicts():
    frame = _frame([("P", "4", "aynı"), ("P", "5", "aynı")])

    report = analyze_reviews(frame)
    same_product_raw = report["duplicate_definitions"][2]

    assert same_product_raw["groups_with_different_ratings"] == 1
    assert same_product_raw["groups_with_conflicting_sentiment"] == 0


def test_duplicate_policy_impacts_are_quantified_by_class():
    frame = _frame(
        [
            ("P1", "4", "aynı"),
            ("P1", "4", "aynı"),
            ("P1", "5", "aynı"),
            ("P2", "2", "aynı"),
            ("P1", "3", " aynı "),
        ]
    )

    policies = {item["policy_id"]: item for item in analyze_reviews(frame)["duplicate_policy_impacts"]}

    assert policies["1_exact_rows_only"]["removed_rows_by_sentiment"]["Olumlu"] == 1
    assert policies["2_one_normalized_representative"]["removed_rows_by_sentiment"] == {
        "Olumsuz": 1,
        "Nötr": 1,
        "Olumlu": 3,
    }
    assert policies["3_group_aware_split"]["removed_rows_total"] == 0
    assert policies["4_quarantine_conflicting_sentiment"]["removed_rows_total"] == 5
    assert policies["5_conflicts_train_only"]["removed_rows_total"] == 0
    assert policies["4_quarantine_conflicting_sentiment"]["removed_percent_by_sentiment"]["Nötr"] == 100.0


def test_empty_and_invalid_rating_inputs_are_handled_without_inference():
    empty = _frame([])
    empty_report = analyze_reviews(empty)
    assert empty_report["dataset"]["row_count"] == 0
    assert empty_report["class_imbalance"]["theoretical_raw_distribution_baseline"]["accuracy"] == 0.0

    unusual = _frame([("P", "6", "örnek"), ("P", "5.5", ""), ("P", "", " \t ")])
    unusual_report = analyze_reviews(unusual)
    assert unusual_report["dataset"]["invalid_rating_count"] == 3
    assert unusual_report["review_length"]["empty_after_diagnostic_normalization_count"] == 2


def test_analysis_does_not_modify_source_and_summary_contains_no_raw_text_or_product_names():
    frame = _frame([("Özel Ürün Adı", "5", "benzersiz ham yorum cümlesi")])
    original = frame.copy(deep=True)

    report = analyze_reviews(frame)
    serialized = json.dumps(report, ensure_ascii=False)

    pd.testing.assert_frame_equal(frame, original)
    assert "benzersiz ham yorum cümlesi" not in serialized
    assert "Özel Ürün Adı" not in serialized
    assert report["linguistic_heuristics"]["identification_completeness_claimed"] is False


def test_run_eda_writes_only_safe_aggregates_and_preserves_input(tmp_path):
    project = tmp_path / "project"
    raw_dir = project / "data" / "raw"
    metrics_dir = project / "reports" / "metrics"
    raw_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    dataset_path = raw_dir / "trendyol.csv"
    dataset_path.write_text(
        "product_name,review_rating,review_body\n"
        "Sentetik Ürün,5,Gözlem amacıyla kullanılan örnek yorum\n"
        "Başka Ürün,3,orta uzunlukta bir örnek\n",
        encoding="utf-8",
    )
    source_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    (metrics_dir / "dataset_verification.json").write_text(
        json.dumps(
            {
                "validation": {"status": "passed"},
                "dataset_file": {
                    "sha256": source_hash,
                    "row_count": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    summary = run_eda(project_root=project, dataset_path=dataset_path)

    summary_path = metrics_dir / "eda_summary.json"
    summary_text = summary_path.read_text(encoding="utf-8")
    assert summary["dataset"]["row_count"] == 2
    assert "Gözlem amacıyla kullanılan örnek yorum" not in summary_text
    assert "Sentetik Ürün" not in summary_text
    assert hashlib.sha256(dataset_path.read_bytes()).hexdigest() == source_hash
    assert len(summary["generated_outputs"]["figures"]) == 7
    assert all((project / path).is_file() for path in summary["generated_outputs"]["figures"])
    assert all((project / path).is_file() for path in summary["generated_outputs"]["aggregate_tables"])


def test_run_eda_rejects_dataset_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.csv"

    with pytest.raises(EDAError, match="proje dışına"):
        run_eda(project_root=project, dataset_path=outside)
