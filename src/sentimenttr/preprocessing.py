"""Deterministik Türkçe metin ön işleme ve güvenli G04 veri üretimi."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from sentimenttr import config
from sentimenttr.dataset import (
    DATASET_FILENAME,
    EXPECTED_COLUMNS,
    SENTIMENT_LABELS,
    _sha256_file,
    sentiment_for_rating,
)

PREPROCESSING_VERSION = 1
OUTPUT_FILENAME = "reviews_cleaned.csv"
SUMMARY_FILENAME = "preprocessing_summary.json"
EMAIL_TOKEN = "<email>"
URL_TOKEN = "<url>"
PHONE_TOKEN = "<phone>"
TURKISH_TRANSLATION = str.maketrans({"I": "ı", "İ": "i"})
CONTROL_PATTERN = re.compile(r"[\x00-\x1f\x7f]")
WHITESPACE_PATTERN = re.compile(r"\s+")
EMAIL_PATTERN = re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])", re.IGNORECASE)
URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?90[\s().-]*)?0?5\d{2}(?:[\s().-]*\d){7}(?!\w)")
URL_TRAILING_PUNCTUATION = ".,!?;:)]}»”’"


class PreprocessingError(ValueError):
    """Girdi doğrulanamadığında veya güvenli çıktı üretilemediğinde yükseltilir."""


def _string_series(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str)


def _mask_url(match: re.Match[str]) -> str:
    value = match.group(0)
    trailing = value[len(value.rstrip(URL_TRAILING_PUNCTUATION)) :]
    return f"{URL_TOKEN}{trailing}"


def preprocess_text_series(values: pd.Series) -> pd.DataFrame:
    """Tek ve vektör uyumlu kuralla normalize metin, temiz metin ve maske sayımları döndürür."""
    source = _string_series(values)
    normalized = (
        source.str.normalize("NFC")
        .str.translate(TURKISH_TRANSLATION)
        .str.lower()
        .str.replace(CONTROL_PATTERN, " ", regex=True)
        .str.replace(WHITESPACE_PATTERN, " ", regex=True)
        .str.strip()
    )

    email_count = normalized.str.count(EMAIL_PATTERN).astype("int64")
    masked = normalized.str.replace(EMAIL_PATTERN, EMAIL_TOKEN, regex=True)
    url_count = masked.str.count(URL_PATTERN).astype("int64")
    masked = masked.str.replace(URL_PATTERN, _mask_url, regex=True)
    phone_count = masked.str.count(PHONE_PATTERN).astype("int64")
    clean_text = (
        masked.str.replace(PHONE_PATTERN, PHONE_TOKEN, regex=True)
        .str.replace(WHITESPACE_PATTERN, " ", regex=True)
        .str.strip()
    )
    return pd.DataFrame(
        {
            "pre_mask_text": normalized,
            "clean_text": clean_text,
            "masked_email_count": email_count,
            "masked_url_count": url_count,
            "masked_phone_count": phone_count,
        },
        index=values.index,
    )


def preprocess_text(value: object) -> str:
    """Bir metni eğitim, değerlendirme ve çıkarımda aynı kuralla işler."""
    return str(preprocess_text_series(pd.Series([value], dtype="object"))["clean_text"].iloc[0])


def _resolve_inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise PreprocessingError("Çıktı veya girdi yolu proje dışına çıkamaz.") from None
    return resolved


def _atomic_write(path: Path, root: Path, writer: Any) -> None:
    safe_path = _resolve_inside(path, root)
    if safe_path.is_symlink():
        raise PreprocessingError("Çıktı hedefi sembolik bağlantı olamaz.")
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".g04-", suffix=safe_path.suffix, dir=safe_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        writer(temporary_path)
        os.replace(temporary_path, safe_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _text_group_id(clean_text: str) -> str:
    digest = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    return f"tg_{digest}"


def _counts_by_sentiment(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["sentiment_label"].value_counts()
    return {label: int(counts.get(label, 0)) for label in ("Olumsuz", "Nötr", "Olumlu")}


def _percentages(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {
        label: round(count / total * 100, 4) if total else 0.0
        for label, count in counts.items()
    }


def _length_summary(values: pd.Series) -> dict[str, int | float | None]:
    if values.empty:
        return {"minimum": None, "maximum": None, "mean": None, "median": None, "p90": None, "p99": None}
    quantiles = values.quantile([0.9, 0.99])
    return {
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "mean": round(float(values.mean()), 4),
        "median": round(float(values.median()), 4),
        "p90": round(float(quantiles.loc[0.9]), 4),
        "p99": round(float(quantiles.loc[0.99]), 4),
    }


def _process_frame(raw_frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in raw_frame.columns]
    if missing_columns:
        raise PreprocessingError("Zorunlu sütunlar eksik: " + ", ".join(missing_columns))
    if list(raw_frame.columns) != list(EXPECTED_COLUMNS):
        raise PreprocessingError("G02’de doğrulanmış özgün sütun şeması değişmiş.")

    original_count = len(raw_frame)
    source = raw_frame.loc[:, list(EXPECTED_COLUMNS)].copy(deep=True)
    for column in EXPECTED_COLUMNS:
        source[column] = _string_series(source[column])

    numeric_ratings = pd.to_numeric(source["review_rating"], errors="coerce")
    valid_ratings = (
        numeric_ratings.notna()
        & numeric_ratings.mod(1).eq(0)
        & numeric_ratings.between(1, 5)
    )
    if not valid_ratings.all():
        raise PreprocessingError("G02’den sonra geçersiz puan bulundu; kayıtlar sessizce atılamaz.")
    source["review_rating"] = numeric_ratings.astype("int64")
    source["sentiment_label"] = source["review_rating"].map(SENTIMENT_LABELS)
    if source["sentiment_label"].isna().any():
        raise PreprocessingError("Puan-sınıf eşlemesi tamamlanamadı.")

    source["source_row_id"] = range(1, original_count + 1)
    source["review_id"] = source["source_row_id"].map(lambda row_id: f"r{row_id:06d}")
    original_class_counts = _counts_by_sentiment(source)

    duplicate_mask = source.duplicated(subset=list(EXPECTED_COLUMNS), keep="first")
    removed_by_class = _counts_by_sentiment(source.loc[duplicate_mask])
    retained = source.loc[~duplicate_mask].copy()
    duplicate_rows_removed = int(duplicate_mask.sum())

    text_results = preprocess_text_series(retained["review_body"])
    retained["raw_char_len"] = retained["review_body"].str.len().astype("int64")
    retained["clean_text"] = text_results["clean_text"]
    retained["char_len"] = retained["clean_text"].str.len().astype("int64")
    retained["is_empty_after_preprocessing"] = retained["clean_text"].eq("")
    for column in ("masked_email_count", "masked_url_count", "masked_phone_count"):
        retained[column] = text_results[column]

    unique_texts = retained["clean_text"].drop_duplicates()
    group_id_map = {text: _text_group_id(text) for text in unique_texts}
    retained["text_group_id"] = retained["clean_text"].map(group_id_map)

    group_sizes = retained.groupby("text_group_id", sort=False).size()
    rating_variety = retained.groupby("text_group_id", sort=False)["review_rating"].nunique()
    sentiment_variety = retained.groupby("text_group_id", sort=False)["sentiment_label"].nunique()
    rating_conflict_ids = rating_variety.index[rating_variety.gt(1)]
    sentiment_conflict_ids = sentiment_variety.index[sentiment_variety.gt(1)]
    retained["has_rating_conflict"] = retained["text_group_id"].isin(rating_conflict_ids)
    retained["has_sentiment_conflict"] = retained["text_group_id"].isin(sentiment_conflict_ids)

    raw_variants_per_normalized = retained.groupby(
        text_results["pre_mask_text"], sort=False
    )["review_body"].nunique()
    normalized_collision_ids = raw_variants_per_normalized.index[raw_variants_per_normalized.gt(1)]
    normalized_collision_sizes = retained.groupby(text_results["pre_mask_text"], sort=False).size()
    new_normalization_collision_groups = int(len(normalized_collision_ids))
    new_normalization_collision_rows = int(normalized_collision_sizes.reindex(normalized_collision_ids).sum())

    pre_mask_variants_per_clean = text_results.groupby("clean_text", sort=False)["pre_mask_text"].nunique()
    masking_collision_ids = pre_mask_variants_per_clean.index[pre_mask_variants_per_clean.gt(1)]
    final_group_sizes = retained.groupby("clean_text", sort=False).size()
    new_masking_collision_groups = int(len(masking_collision_ids))
    new_masking_collision_rows = int(final_group_sizes.reindex(masking_collision_ids).sum())

    final_class_counts = _counts_by_sentiment(retained)
    empty_by_class = _counts_by_sentiment(retained.loc[retained["is_empty_after_preprocessing"]])
    mask_counts_by_class: dict[str, dict[str, int]] = {}
    for label, group in retained.groupby("sentiment_label", sort=False):
        mask_counts_by_class[str(label)] = {
            "email": int(group["masked_email_count"].sum()),
            "url": int(group["masked_url_count"].sum()),
            "phone": int(group["masked_phone_count"].sum()),
        }

    conflict_group_ids = set(sentiment_conflict_ids)
    conflict_rows = retained.loc[retained["text_group_id"].isin(conflict_group_ids)]
    conflict_rows_by_class = _counts_by_sentiment(conflict_rows)
    conflict_rating_group_count = int(len(rating_conflict_ids))
    conflict_sentiment_group_count = int(len(sentiment_conflict_ids))
    final_duplicate_group_count = int(group_sizes.gt(1).sum())
    final_duplicate_affected_rows = int(group_sizes.loc[group_sizes.gt(1)].sum())
    final_duplicate_extra_rows = int((group_sizes.loc[group_sizes.gt(1)] - 1).sum())

    summary = {
        "raw_row_count": original_count,
        "exact_duplicate_rows_removed": duplicate_rows_removed,
        "exact_duplicate_rows_removed_by_sentiment": removed_by_class,
        "other_rows_removed": 0,
        "empty_after_preprocessing_rows": int(retained["is_empty_after_preprocessing"].sum()),
        "empty_after_preprocessing_rows_by_sentiment": empty_by_class,
        "final_retained_row_count": len(retained),
        "accounting": {
            "raw_equals_retained_plus_removals": original_count == len(retained) + duplicate_rows_removed,
            "retained_plus_exact_duplicates_removed": len(retained) + duplicate_rows_removed,
        },
        "original_class_counts": original_class_counts,
        "original_class_percentages": _percentages(original_class_counts),
        "final_class_counts": final_class_counts,
        "final_class_percentages": _percentages(final_class_counts),
        "class_retention_rates_percent": {
            label: round(final_class_counts[label] / original_class_counts[label] * 100, 4)
            if original_class_counts[label]
            else 0.0
            for label in original_class_counts
        },
        "texts_changed_by_preprocessing": int(
            (retained["review_body"] != retained["clean_text"]).sum()
        ),
        "privacy_masking": {
            "replacement_tokens": {"email": EMAIL_TOKEN, "url": URL_TOKEN, "phone": PHONE_TOKEN},
            "matches_by_type": {
                "email": int(retained["masked_email_count"].sum()),
                "url": int(retained["masked_url_count"].sum()),
                "phone": int(retained["masked_phone_count"].sum()),
            },
            "matches_by_sentiment": mask_counts_by_class,
            "complete_anonymization_claimed": False,
        },
        "final_text": {
            "unique_clean_text_count": int(retained["clean_text"].nunique()),
            "final_duplicate_text_group_count": final_duplicate_group_count,
            "records_in_final_duplicate_text_groups": final_duplicate_affected_rows,
            "redundant_rows_beyond_first_in_final_text_groups": final_duplicate_extra_rows,
            "rating_conflict_group_count": conflict_rating_group_count,
            "rating_conflict_record_count": int(
                retained.loc[retained["has_rating_conflict"]].shape[0]
            ),
            "sentiment_conflict_group_count": conflict_sentiment_group_count,
            "sentiment_conflict_record_count": len(conflict_rows),
            "sentiment_conflict_records_by_class": conflict_rows_by_class,
            "new_normalization_collision_groups": new_normalization_collision_groups,
            "records_in_new_normalization_collision_groups": new_normalization_collision_rows,
            "new_masking_collision_groups": new_masking_collision_groups,
            "records_in_new_masking_collision_groups": new_masking_collision_rows,
        },
        "final_clean_char_len": _length_summary(retained["char_len"]),
    }

    output_columns = [
        "review_id",
        "source_row_id",
        "product_name",
        "review_body",
        "clean_text",
        "review_rating",
        "sentiment_label",
        "raw_char_len",
        "char_len",
        "text_group_id",
        "has_rating_conflict",
        "has_sentiment_conflict",
        "is_empty_after_preprocessing",
    ]
    return retained.loc[:, output_columns], summary


def run_preprocessing(
    *,
    project_root: Path | None = None,
    raw_csv_path: Path | None = None,
    processed_csv_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """G02 doğrulamasını izleyerek ham CSV'den model-ready ara veriyi üretir."""
    root = (project_root or config.PROJECT_ROOT).resolve()
    raw_path = _resolve_inside(raw_csv_path or root / "data" / "raw" / DATASET_FILENAME, root)
    output_path = _resolve_inside(
        processed_csv_path or root / "data" / "processed" / OUTPUT_FILENAME, root
    )
    report_path = _resolve_inside(
        summary_path or root / "reports" / "metrics" / SUMMARY_FILENAME, root
    )
    verification_path = _resolve_inside(
        root / "reports" / "metrics" / "dataset_verification.json", root
    )
    if not raw_path.is_file() or not verification_path.is_file():
        raise PreprocessingError("G02 doğrulanmış CSV veya doğrulama raporu bulunamadı.")

    try:
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise PreprocessingError("G02 doğrulama raporu okunamadı.") from None
    expected_hash = verification.get("dataset_file", {}).get("sha256")
    if verification.get("validation", {}).get("status") != "passed" or not expected_hash:
        raise PreprocessingError("G02 raporu geçerli CSV doğrulamasını doğrulamıyor.")

    raw_hash_before = _sha256_file(raw_path)
    if raw_hash_before != expected_hash:
        raise PreprocessingError("Ham CSV SHA-256 değeri G02 raporuyla uyuşmuyor.")
    try:
        raw_frame = pd.read_csv(
            raw_path,
            encoding="utf-8",
            dtype=str,
            keep_default_na=False,
            on_bad_lines="error",
        )
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise PreprocessingError("G02 ham CSV güvenli biçimde okunamadı.") from None

    if len(raw_frame) != verification.get("dataset_file", {}).get("row_count"):
        raise PreprocessingError("Ham CSV satır sayısı G02 raporuyla uyuşmuyor.")
    cleaned, summary = _process_frame(raw_frame)
    summary.update(
        {
            "schema_version": 1,
            "preprocessing_version": PREPROCESSING_VERSION,
            "source": {
                "filename": raw_path.name,
                "sha256": raw_hash_before,
                "g02_report": "reports/metrics/dataset_verification.json",
            },
            "outputs": {
                "processed_dataset": "data/processed/reviews_cleaned.csv",
                "summary": "reports/metrics/preprocessing_summary.json",
            },
            "raw_dataset_modified": False,
            "split_assignments_created": False,
        }
    )

    def write_csv(temporary_path: Path) -> None:
        cleaned.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )

    def write_json(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")

    _atomic_write(output_path, root, write_csv)
    _atomic_write(report_path, root, write_json)
    if _sha256_file(raw_path) != raw_hash_before:
        raise PreprocessingError("İşlem sırasında ham CSV checksum'ı değişti.")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Türkçe yorumları deterministik biçimde ön işler.")
    parser.parse_args(argv)
    started = time.perf_counter()
    try:
        summary = run_preprocessing()
    except PreprocessingError as error:
        print(f"G04 ön işleme başarısız: {error}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    print(
        "G04 tamamlandı: "
        f"{summary['raw_row_count']:,} ham satır, "
        f"{summary['exact_duplicate_rows_removed']:,} tam tekrar kaldırıldı, "
        f"{summary['final_retained_row_count']:,} satır korundu; "
        f"süre {elapsed:.2f} sn."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
