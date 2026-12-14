import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from sentimenttr.dataset import EXPECTED_COLUMNS
from sentimenttr.preprocessing import (
    PreprocessingError,
    _process_frame,
    preprocess_text,
    preprocess_text_series,
    run_preprocessing,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def test_turkish_case_unicode_and_whitespace_normalization():
    assert preprocess_text(" IŞIK\tİYİ  ") == "ışık iyi"
    assert preprocess_text("cafe\u0301") == "café"
    assert preprocess_text("   ") == ""


def test_negation_suffix_punctuation_emoji_and_meaningful_numbers_are_preserved():
    examples = [
        "güzel değil",
        "hiç beğenmedim",
        "tavsiye etmiyorum",
        "kötü değil",
        "ürün iyi ama kargo kötü",
        "memnun kalmadım",
        "sakın almayın",
        "fena değil",
    ]
    for example in examples:
        assert preprocess_text(example) == example
    text = "Ürün #123, 40x60 ölçü, 249,90 TL!!! 😊 çoook güzel"
    result = preprocess_text(text)
    assert "123" in result and "40x60" in result and "249,90" in result
    assert "!!!" in result and "😊" in result and "çoook" in result


def test_control_characters_become_safe_whitespace():
    assert preprocess_text("iyi\x00\x07ürün") == "iyi ürün"
    assert preprocess_text("a\tb\nc") == "a b c"


def test_conservative_email_url_and_turkish_mobile_masking():
    result = preprocess_text_series(
        pd.Series(["Bana Test.User@example.com yaz: https://ornek.test/yol. Tel +90 (532) 123 45 67!"])
    ).iloc[0]

    assert result["clean_text"] == "bana <email> yaz: <url>. tel <phone>!"
    assert result["masked_email_count"] == 1
    assert result["masked_url_count"] == 1
    assert result["masked_phone_count"] == 1


def test_non_sensitive_numbers_and_non_phone_serials_are_not_masked():
    result = preprocess_text_series(pd.Series(["Model X5 2024, 12 mm, 45 TL, 1234567890"]))
    row = result.iloc[0]

    assert row["clean_text"] == "model x5 2024, 12 mm, 45 tl, 1234567890"
    assert row["masked_phone_count"] == 0
    assert row["masked_email_count"] == 0
    assert row["masked_url_count"] == 0


def test_scalar_and_vector_preprocessing_share_identical_results():
    values = pd.Series(["IŞIK değil 😊", "  iyi\tama kötü  ", None, "www.ornek.test!"])
    batch = preprocess_text_series(values)

    assert batch["clean_text"].tolist() == [preprocess_text(value) for value in values]


def test_exact_duplicates_keep_first_source_row_and_stable_ids():
    frame = _frame(
        [
            ("P1", "4", "Güzel değil!!!"),
            ("P1", "4", "Güzel değil!!!"),
            ("P2", "5", "GÜZEL DEĞİL!!!"),
        ]
    )

    processed, summary = _process_frame(frame)

    assert summary["exact_duplicate_rows_removed"] == 1
    assert summary["exact_duplicate_rows_removed_by_sentiment"]["Olumlu"] == 1
    assert processed["source_row_id"].tolist() == [1, 3]
    assert processed["review_id"].tolist() == ["r000001", "r000003"]
    assert processed["clean_text"].nunique() == 1
    assert processed["text_group_id"].nunique() == 1
    assert processed["has_rating_conflict"].all()
    assert not processed["has_sentiment_conflict"].any()
    assert processed["char_len"].tolist() == processed["clean_text"].str.len().tolist()
    assert summary["accounting"]["raw_equals_retained_plus_removals"] is True


def test_conflicting_sentiment_is_distinct_from_different_same_class_ratings():
    frame = _frame(
        [
            ("P1", "4", "aynı ürün iyi"),
            ("P2", "5", "aynı ürün iyi"),
            ("P3", "3", "aynı ürün iyi"),
            ("P4", "2", "başka metin"),
        ]
    )

    processed, summary = _process_frame(frame)
    first_group = processed.loc[processed["review_body"].eq("aynı ürün iyi")]
    second_group = processed.loc[processed["review_body"].eq("başka metin")].iloc[0]

    assert first_group["has_rating_conflict"].all()
    assert first_group["has_sentiment_conflict"].all()
    assert not bool(second_group["has_rating_conflict"])
    assert not bool(second_group["has_sentiment_conflict"])
    assert summary["final_text"]["rating_conflict_group_count"] == 1
    assert summary["final_text"]["sentiment_conflict_group_count"] == 1
    assert summary["final_text"]["sentiment_conflict_records_by_class"] == {
        "Olumsuz": 0,
        "Nötr": 1,
        "Olumlu": 2,
    }


def test_post_masking_collisions_are_counted_and_groups_remain_intact():
    frame = _frame(
        [
            ("P1", "4", "ileti a@example.com lütfen"),
            ("P2", "5", "ileti b@example.com lütfen"),
            ("P3", "3", "ileti c@example.com lütfen"),
        ]
    )

    processed, summary = _process_frame(frame)

    assert processed["clean_text"].nunique() == 1
    assert processed["text_group_id"].nunique() == 1
    assert summary["privacy_masking"]["matches_by_type"]["email"] == 3
    assert summary["final_text"]["new_masking_collision_groups"] == 1
    assert summary["final_text"]["records_in_new_masking_collision_groups"] == 3
    assert processed["has_sentiment_conflict"].all()


def test_empty_after_preprocessing_is_kept_and_flagged():
    frame = _frame([("P", "3", "\x00\t\n")])

    processed, summary = _process_frame(frame)

    assert len(processed) == 1
    assert processed.iloc[0]["clean_text"] == ""
    assert bool(processed.iloc[0]["is_empty_after_preprocessing"])
    assert summary["other_rows_removed"] == 0
    assert summary["empty_after_preprocessing_rows_by_sentiment"]["Nötr"] == 1


def test_invalid_ratings_fail_instead_of_silently_discarding_records():
    frame = _frame([("P", "6", "örnek")])

    with pytest.raises(PreprocessingError, match="geçersiz puan"):
        _process_frame(frame)


def test_pipeline_is_deterministic_idempotent_and_keeps_raw_input(tmp_path):
    root = tmp_path / "project"
    raw_dir = root / "data" / "raw"
    metrics_dir = root / "reports" / "metrics"
    raw_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    raw_path = raw_dir / "trendyol.csv"
    raw_path.write_text(
        "product_name,review_rating,review_body\n"
        "Ürün A,5,harika değil ama iyi 😊\n"
        "Ürün B,3,aynı e-posta denetimi a@example.com\n",
        encoding="utf-8",
    )
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    (metrics_dir / "dataset_verification.json").write_text(
        json.dumps(
            {
                "validation": {"status": "passed"},
                "dataset_file": {"sha256": raw_hash, "row_count": 2},
            }
        ),
        encoding="utf-8",
    )

    first = run_preprocessing(project_root=root)
    output_path = root / "data" / "processed" / "reviews_cleaned.csv"
    summary_path = metrics_dir / "preprocessing_summary.json"
    first_output_hash = hashlib.sha256(output_path.read_bytes()).hexdigest()
    first_summary = summary_path.read_bytes()
    second = run_preprocessing(project_root=root)

    assert first["final_retained_row_count"] == 2
    assert second["final_retained_row_count"] == 2
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == raw_hash
    assert hashlib.sha256(output_path.read_bytes()).hexdigest() == first_output_hash
    assert summary_path.read_bytes() == first_summary
    assert "a@example.com" not in summary_path.read_text(encoding="utf-8")
    assert output_path.is_file()


def test_pipeline_rejects_output_paths_outside_project(tmp_path):
    root = tmp_path / "project"
    raw_dir = root / "data" / "raw"
    metrics_dir = root / "reports" / "metrics"
    raw_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    raw_path = raw_dir / "trendyol.csv"
    raw_path.write_text("product_name,review_rating,review_body\nP,5,iyi\n", encoding="utf-8")
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    (metrics_dir / "dataset_verification.json").write_text(
        json.dumps({"validation": {"status": "passed"}, "dataset_file": {"sha256": digest, "row_count": 1}}),
        encoding="utf-8",
    )
    outside = tmp_path / "outside.csv"

    with pytest.raises(PreprocessingError, match="proje dışına"):
        run_preprocessing(project_root=root, processed_csv_path=outside)

    assert not outside.exists()
