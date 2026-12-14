"""Türkçe ürün yorumları için ham-veri EDA'sı ve güvenli agregat çıktılar."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.dataset import (
    DATASET_FILENAME,
    EXPECTED_COLUMNS,
    REPORT_FILENAME,
    SENTIMENT_LABELS,
    DatasetAcquisitionError,
    _sha256_file,
    inspect_csv,
)

CLASS_ORDER = ("Olumsuz", "Nötr", "Olumlu")
CLASS_COLORS = {"Olumlu": "#2f855a", "Nötr": "#d69e2e", "Olumsuz": "#c53030"}
RATING_COLORS = (
    CLASS_COLORS["Olumsuz"],
    CLASS_COLORS["Olumsuz"],
    CLASS_COLORS["Nötr"],
    CLASS_COLORS["Olumlu"],
    CLASS_COLORS["Olumlu"],
)
TURKISH_TRANSLATION = str.maketrans({"I": "ı", "İ": "i"})
TURKISH_CHARACTERS = frozenset("çğıöşüÇĞİÖŞÜ")
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?90[\s().-]*)?0?5\d{2}(?:[\s().-]*\d){7}(?!\w)"
)
REPEATED_CHARACTER_PATTERN = re.compile(r"(.)\1{2,}", re.DOTALL)
NEGATION_PATTERNS = {
    "değil": re.compile(r"\bdeğil\b"),
    "yok": re.compile(r"\byok\b"),
    "hiç": re.compile(r"\bhiç\b"),
    "asla": re.compile(r"\basla\b"),
    "olmadı": re.compile(r"\bolmadı\b"),
    "olmamış": re.compile(r"\bolmamış\b"),
    "beğenmedim_türü": re.compile(r"\bbeğenmed\w*\b"),
}
COMMON_TURKISH_TERM_PATTERNS = {
    term: re.compile(rf"\b{term}\b")
    for term in ("ve", "bir", "bu", "çok", "daha", "ürün", "ama", "fakat", "için", "ile", "var")
}
POSITIVE_CUE_PATTERN = re.compile(
    r"\b(?:iyi|güzel|harika|mükemmel|memnun|teşekkür|tavsiye)\w*\b"
)
NEGATIVE_CUE_PATTERN = re.compile(
    r"\b(?:kötü|berbat|fena|sorun|şikayet|iade|pişman|beğenmed\w*|değil|yok)\b"
)


class EDAError(ValueError):
    """Girdi veya çıktı yolu EDA için güvenli değil ya da doğrulanamadı."""


def normalize_turkish_text(text: str) -> str:
    """Yalnızca tanısal eşleştirme için NFC, Türkçe I/İ ve boşluk düzenler."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    normalized = unicodedata.normalize("NFC", text).translate(TURKISH_TRANSLATION).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def _text_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str)


def _normalize_turkish_series(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.normalize("NFC")
        .str.translate(TURKISH_TRANSLATION)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _safe_round(value: float | int | None, digits: int = 4) -> float | int | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return round(float(value), digits)


def _distribution(values: pd.Series) -> dict[str, Any]:
    if values.empty:
        return {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "percentiles": {"p25": None, "p50": None, "p75": None, "p90": None, "p95": None, "p99": None},
        }
    quantiles = values.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    return {
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "mean": _safe_round(values.mean()),
        "median": _safe_round(values.median()),
        "percentiles": {
            name: _safe_round(quantiles.loc[quantile])
            for name, quantile in (
                ("p25", 0.25),
                ("p50", 0.5),
                ("p75", 0.75),
                ("p90", 0.9),
                ("p95", 0.95),
                ("p99", 0.99),
            )
        },
    }


def _sentiment_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["sentiment_label"].value_counts()
    return {label: int(counts.get(label, 0)) for label in CLASS_ORDER}


def _group_metrics(
    frame: pd.DataFrame,
    keys: list[str],
    definition: str,
    sentiment_column: str = "sentiment_label",
) -> dict[str, Any]:
    grouped = frame.groupby(keys, sort=False, dropna=False)
    group_sizes = grouped.size()
    duplicate_sizes = group_sizes.loc[group_sizes.gt(1)]
    rating_variety = grouped["review_rating"].nunique(dropna=False)
    sentiment_variety = grouped[sentiment_column].nunique(dropna=False)
    rating_conflict_sizes = group_sizes.reindex(rating_variety.index[rating_variety.gt(1)])
    sentiment_conflict_sizes = group_sizes.reindex(sentiment_variety.index[sentiment_variety.gt(1)])

    duplicate_mask = grouped[sentiment_column].transform("size").gt(1)
    rating_conflict_mask = grouped["review_rating"].transform("nunique").gt(1)
    sentiment_conflict_mask = grouped[sentiment_column].transform("nunique").gt(1)

    def class_counts(mask: pd.Series) -> dict[str, int]:
        counts = frame.loc[mask, sentiment_column].value_counts()
        return {label: int(counts.get(label, 0)) for label in CLASS_ORDER}

    return {
        "definition": definition,
        "group_count": int(len(duplicate_sizes)),
        "affected_rows": int(duplicate_sizes.sum()),
        "redundant_rows_beyond_first": int((duplicate_sizes - 1).sum()),
        "groups_with_different_ratings": int(len(rating_conflict_sizes)),
        "rows_in_different_rating_groups": int(rating_conflict_sizes.sum()),
        "groups_with_conflicting_sentiment": int(len(sentiment_conflict_sizes)),
        "rows_in_conflicting_sentiment_groups": int(sentiment_conflict_sizes.sum()),
        "affected_rows_by_sentiment": class_counts(duplicate_mask),
        "different_rating_rows_by_sentiment": class_counts(rating_conflict_mask),
        "conflicting_sentiment_rows_by_sentiment": class_counts(sentiment_conflict_mask),
    }
def _policy_impacts(frame: pd.DataFrame, original_counts: dict[str, int]) -> list[dict[str, Any]]:
    dropped: dict[str, dict[str, int]] = {
        policy_id: {label: 0 for label in CLASS_ORDER}
        for policy_id in (
            "1_exact_rows_only",
            "2_one_normalized_representative",
            "3_group_aware_split",
            "4_quarantine_conflicting_sentiment",
            "5_conflicts_train_only",
        )
    }

    exact_group_sizes = frame.groupby(
        ["product_name", "review_rating", "review_body"], sort=False, dropna=False
    ).size()
    exact_duplicate_groups = exact_group_sizes.loc[exact_group_sizes.gt(1)]
    exact_extra_rows = exact_duplicate_groups - 1
    exact_labels = frame.drop_duplicates(
        ["product_name", "review_rating", "review_body"]
    ).set_index(["product_name", "review_rating", "review_body"])["sentiment_label"]
    exact_extra_by_label = exact_extra_rows.groupby(exact_labels.reindex(exact_extra_rows.index)).sum()
    for label, count in exact_extra_by_label.items():
        if label in dropped["1_exact_rows_only"]:
            dropped["1_exact_rows_only"][str(label)] = int(count)

    normalized_rows = frame.loc[frame["normalized_text"].ne("")]
    label_sizes = normalized_rows.groupby(
        ["normalized_text", "sentiment_label"], sort=False, dropna=False
    ).size()
    labels_per_text = label_sizes.groupby(level="normalized_text").size()
    conflicting_texts = labels_per_text.index[labels_per_text.gt(1)]
    consistent_texts = labels_per_text.index[labels_per_text.eq(1)]
    conflict_rows_by_label = label_sizes.loc[
        label_sizes.index.get_level_values("normalized_text").isin(conflicting_texts)
    ].groupby(level="sentiment_label").sum()
    for label, count in conflict_rows_by_label.items():
        if label in CLASS_ORDER:
            dropped["2_one_normalized_representative"][str(label)] += int(count)
            dropped["4_quarantine_conflicting_sentiment"][str(label)] += int(count)

    consistent_sizes = label_sizes.loc[
        label_sizes.index.get_level_values("normalized_text").isin(consistent_texts)
    ]
    consistent_extra_by_label = (consistent_sizes - 1).groupby(level="sentiment_label").sum()
    for label, count in consistent_extra_by_label.items():
        if label in CLASS_ORDER:
            dropped["2_one_normalized_representative"][str(label)] += int(count)

    policy_specs = (
        (
            "1_exact_rows_only",
            "Yalnız tam satır tekrarlarını kaldır",
            "Aynı ürün, puan ve metindeki fazla satırları sil; kalan metin gruplarını G06'da bölme.",
        ),
        (
            "2_one_normalized_representative",
            "Tutarlı normalize metinde tek temsilci",
            "Tutarlı duygu etiketli her normalize metinden bir satır tut; çelişkili grupları karantinaya al.",
        ),
        (
            "3_group_aware_split",
            "Tüm kayıtları koru, normalize grubu bölme",
            "Kayıt silme; aynı normalize metin grubunu tek veri bölümünde tut.",
        ),
        (
            "4_quarantine_conflicting_sentiment",
            "Yalnız duygu çelişkili grupları karantinaya al",
            "Tutarlı tekrarları koru; farklı türetilmiş sınıfları olan grupları modelleme öncesi ayır.",
        ),
        (
            "5_conflicts_train_only",
            "Çelişkili grupları yalnız eğitimde tut",
            "Kayıt silme; çelişkili metin gruplarını tek parça halinde yalnız eğitim bölümüne ata.",
        ),
    )

    results: list[dict[str, Any]] = []
    for policy_id, name, description in policy_specs:
        removed = {label: int(dropped[policy_id][label]) for label in CLASS_ORDER}
        retained = {label: original_counts[label] - removed[label] for label in CLASS_ORDER}
        results.append(
            {
                "policy_id": policy_id,
                "policy": name,
                "description": description,
                "original_rows_by_sentiment": original_counts.copy(),
                "removed_rows_by_sentiment": removed,
                "retained_rows_by_sentiment": retained,
                "removed_rows_total": sum(removed.values()),
                "retained_rows_total": sum(retained.values()),
                "removed_percent_by_sentiment": {
                    label: _safe_round(removed[label] / original_counts[label] * 100)
                    if original_counts[label]
                    else 0.0
                    for label in CLASS_ORDER
                },
            }
        )
    return results


def _linguistic_markers(texts: pd.Series, normalized_texts: pd.Series) -> dict[str, Any]:
    texts = texts.fillna("").astype(str)
    normalized_texts = normalized_texts.fillna("").astype(str)
    flag_patterns = {
        "turkish_specific_characters": re.compile(r"[çğıöşüÇĞİÖŞÜ]"),
        "uppercase_letters": re.compile(r"[A-ZÇĞİÖŞÜ]"),
        "lowercase_letters": re.compile(r"[a-zçğıöşü]"),
        "punctuation": re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~…،؛؟«»‹›“”‘’—–‐‑]"),
        "emoji_heuristic": re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]"),
        "digits": re.compile(r"\d"),
        "url_heuristic": URL_PATTERN,
        "email_heuristic": EMAIL_PATTERN,
        "turkish_phone_heuristic": PHONE_PATTERN,
    }
    counts = {
        name: int(texts.str.contains(pattern, na=False).sum())
        for name, pattern in flag_patterns.items()
    }
    counts["repeated_character_runs"] = int(
        texts.str.findall(REPEATED_CHARACTER_PATTERN).str.len().gt(0).sum()
    )
    negation_counts = {
        name: int(normalized_texts.str.contains(pattern, na=False).sum())
        for name, pattern in NEGATION_PATTERNS.items()
    }
    common_term_occurrences = {
        term: int(normalized_texts.str.count(pattern).sum())
        for term, pattern in COMMON_TURKISH_TERM_PATTERNS.items()
    }
    mixed_cue_count = int(
        (
            normalized_texts.str.contains(POSITIVE_CUE_PATTERN, na=False)
            & normalized_texts.str.contains(NEGATIVE_CUE_PATTERN, na=False)
        ).sum()
    )
    row_count = len(texts)
    return {
        "review_counts": {name: int(counts[name]) for name in sorted(counts)},
        "review_percentages": {
            name: _safe_round(counts[name] / row_count * 100) if row_count else 0.0
            for name in sorted(counts)
        },
        "predefined_negation_expression_review_counts": {
            name: negation_counts[name] for name in NEGATION_PATTERNS
        },
        "fixed_common_turkish_term_occurrences": {
            term: common_term_occurrences[term] for term in COMMON_TURKISH_TERM_PATTERNS
        },
        "common_term_counts_are_unconditioned_and_not_used_for_feature_selection": True,
        "reviews_with_both_positive_and_negative_cues": mixed_cue_count,
        "heuristics_are_approximate": True,
        "identification_completeness_claimed": False,
    }


def analyze_reviews(source_frame: pd.DataFrame) -> dict[str, Any]:
    """Ham satırlardan yalnızca güvenli agregatlar üretir; girdiyi değiştirmez."""
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in source_frame.columns]
    if missing_columns:
        raise EDAError("Zorunlu sütunlar eksik: " + ", ".join(missing_columns))

    original_rows = len(source_frame)
    unexpected_columns = [column for column in source_frame.columns if column not in EXPECTED_COLUMNS]
    work = source_frame.loc[:, list(EXPECTED_COLUMNS)].copy(deep=True)
    source_text_columns = {
        column: _text_series(source_frame[column]) for column in source_frame.columns
    }
    for column in ("product_name", "review_rating", "review_body"):
        work[column] = source_text_columns[column]

    ratings_numeric = pd.to_numeric(work["review_rating"], errors="coerce")
    valid_ratings = (
        ratings_numeric.notna()
        & ratings_numeric.mod(1).eq(0)
        & ratings_numeric.between(1, 5)
    )
    work["rating_integer"] = ratings_numeric.where(valid_ratings).astype("Int64")
    work["sentiment_label"] = work["rating_integer"].map(SENTIMENT_LABELS).fillna("Geçersiz")
    work["normalized_text"] = _normalize_turkish_series(work["review_body"])
    work["character_count"] = work["review_body"].str.len().astype("int64")
    work["word_count"] = work["review_body"].str.split().str.len().astype("int64")

    row_count = len(work)
    rating_counts = {
        str(rating): int((work["rating_integer"] == rating).sum()) for rating in range(1, 6)
    }
    class_counts = _sentiment_counts(work)
    valid_rating_count = sum(rating_counts.values())
    rating_distribution = [
        {
            "rating": rating,
            "count": rating_counts[str(rating)],
            "percentage": _safe_round(
                rating_counts[str(rating)] / valid_rating_count * 100
            )
            if valid_rating_count
            else 0.0,
        }
        for rating in range(1, 6)
    ]
    sentiment_distribution = [
        {
            "sentiment": label,
            "count": class_counts[label],
            "percentage": _safe_round(class_counts[label] / row_count * 100) if row_count else 0.0,
        }
        for label in CLASS_ORDER
    ]

    majority_label = max(CLASS_ORDER, key=lambda label: class_counts[label]) if row_count else None
    majority_count = class_counts[majority_label] if majority_label else 0
    majority_accuracy = majority_count / row_count if row_count else 0.0
    majority_f1 = (
        2 * majority_count / (2 * majority_count + row_count - majority_count)
        if row_count and majority_count
        else 0.0
    )

    text_rows = work.loc[work["review_body"].str.strip().ne("")].copy()
    raw_unique_texts = int(text_rows["review_body"].nunique())
    normalized_unique_texts = int(text_rows["normalized_text"].nunique())
    rows_changed_by_normalization = int(
        (work["review_body"] != work["normalized_text"]).sum()
    )
    empty_after_normalization = int(work["normalized_text"].eq("").sum())

    duplicate_specs = (
        (
            "A",
            "Tüm özgün sütunlarda tam satır",
            list(source_frame.columns),
            source_frame.assign(__eda_sentiment_label=work["sentiment_label"].to_numpy()),
        ),
        ("B", "Ürünler arasında birebir ham yorum metni", ["review_body"], text_rows),
        (
            "C",
            "Aynı ürün içinde birebir ham yorum metni",
            ["product_name", "review_body"],
            text_rows,
        ),
        ("D", "Ürünler arasında tanısal normalize metin", ["normalized_text"], text_rows),
        (
            "E",
            "Aynı ürün içinde tanısal normalize metin",
            ["product_name", "normalized_text"],
            text_rows,
        ),
    )
    duplicate_definitions = [
        _group_metrics(
            group_frame,
            keys,
            f"{letter}: {description}",
            sentiment_column="__eda_sentiment_label" if letter == "A" else "sentiment_label",
        )
        for letter, description, keys, group_frame in duplicate_specs
    ]
    policies = _policy_impacts(work, class_counts)

    character_distribution = _distribution(work["character_count"])
    word_distribution = _distribution(work["word_count"])
    length_by_sentiment: list[dict[str, Any]] = []
    for label in CLASS_ORDER:
        class_rows = work.loc[work["sentiment_label"].eq(label)]
        length_by_sentiment.append(
            {
                "sentiment": label,
                "row_count": len(class_rows),
                "character_count": _distribution(class_rows["character_count"]),
                "word_count": _distribution(class_rows["word_count"]),
                "very_short_at_most_5_characters": int(class_rows["character_count"].le(5).sum()),
                "very_short_at_most_3_words": int(class_rows["word_count"].le(3).sum()),
            }
        )
    p99_character_count = character_distribution["percentiles"]["p99"]
    extremely_long_count = (
        int(work["character_count"].gt(p99_character_count).sum())
        if p99_character_count is not None
        else 0
    )

    product_counts = work.groupby("product_name", sort=False, dropna=False).size()
    ordered_product_counts = product_counts.sort_values(ascending=False)
    product_total = len(ordered_product_counts)
    product_concentration = {
        f"top_{percent}_percent_review_share": _safe_round(
            ordered_product_counts.head(max(1, math.ceil(product_total * percent / 100))).sum()
            / row_count
            * 100
        )
        if row_count and product_total
        else 0.0
        for percent in (1, 5, 10)
    }
    product_distribution = _distribution(product_counts)
    product_bins = ((1, 1, "1"), (2, 5, "2–5"), (6, 10, "6–10"), (11, 25, "11–25"), (26, 50, "26–50"), (51, 100, "51–100"), (101, None, ">100"))
    product_frequency = []
    for lower, upper, label in product_bins:
        mask = product_counts.ge(lower) if upper is None else product_counts.between(lower, upper)
        matching = product_counts.loc[mask]
        product_frequency.append(
            {
                "reviews_per_product_bin": label,
                "product_count": int(len(matching)),
                "review_count": int(matching.sum()),
            }
        )

    linguistic = _linguistic_markers(work["review_body"], work["normalized_text"])
    rating_value_types = {
        "integer": int((ratings_numeric.notna() & ratings_numeric.mod(1).eq(0)).sum()),
        "non_integer_or_non_numeric": int((~ratings_numeric.notna() | ratings_numeric.mod(1).ne(0)).sum()),
        "out_of_range": int((ratings_numeric.notna() & ~ratings_numeric.between(1, 5)).sum()),
    }

    return {
        "dataset": {
            "row_count": row_count,
            "column_count": len(source_frame.columns),
            "columns": list(source_frame.columns),
            "csv_storage_types": {column: "string" for column in source_frame.columns},
            "logical_types": {
                "product_name": "string",
                "review_rating": "integer-like rating validated from text",
                "review_body": "string",
            },
            "unexpected_columns": unexpected_columns,
            "missing_values_by_column": {
                column: int(source_frame[column].isna().sum()) for column in source_frame.columns
            },
            "blank_values_by_column": {
                column: int(source_text_columns[column].eq("").sum())
                for column in source_frame.columns
            },
            "whitespace_only_values_by_column": {
                column: int(
                    source_text_columns[column].str.isspace().fillna(False).sum()
                )
                for column in source_frame.columns
            },
            "invalid_rating_count": int((~valid_ratings).sum()),
            "rating_value_types": rating_value_types,
            "labels_are_rating_derived_not_human_annotated": True,
        },
        "rating_distribution": rating_distribution,
        "sentiment_distribution": sentiment_distribution,
        "class_imbalance": {
            "majority_class": majority_label,
            "majority_to_neutral_ratio": _safe_round(
                class_counts["Olumlu"] / class_counts["Nötr"]
            )
            if class_counts["Nötr"]
            else None,
            "majority_to_negative_ratio": _safe_round(
                class_counts["Olumlu"] / class_counts["Olumsuz"]
            )
            if class_counts["Olumsuz"]
            else None,
            "minority_to_minority_ratio": _safe_round(
                max(class_counts["Nötr"], class_counts["Olumsuz"])
                / min(class_counts["Nötr"], class_counts["Olumsuz"])
            )
            if min(class_counts["Nötr"], class_counts["Olumsuz"])
            else None,
            "theoretical_raw_distribution_baseline": {
                "prediction": "Her örneği en sık sınıf olarak tahmin et",
                "accuracy": _safe_round(majority_accuracy),
                "macro_f1": _safe_round(majority_f1 / len(CLASS_ORDER)),
                "trained_model_result": False,
            },
        },
        "review_length": {
            "characters": character_distribution,
            "whitespace_based_words": word_distribution,
            "very_short_at_most_5_characters": int(work["character_count"].le(5).sum()),
            "very_short_at_most_3_words": int(work["word_count"].le(3).sum()),
            "extremely_long_threshold_characters_strictly_greater_than_p99": p99_character_count,
            "extremely_long_review_count": extremely_long_count,
            "empty_after_diagnostic_normalization_count": empty_after_normalization,
            "by_sentiment": length_by_sentiment,
        },
        "products": {
            "unique_product_count": product_total,
            "review_count_per_product": product_distribution,
            "review_share_by_top_product_groups": product_concentration,
            "frequency_bins": product_frequency,
        },
        "linguistic_heuristics": linguistic,
        "diagnostic_normalization": {
            "description": "NFC, Türkçe I/İ küçük harf eşlemesi, baş/son boşluk kırpma ve ardışık boşlukları birleştirme.",
            "distinct_nonblank_raw_texts": raw_unique_texts,
            "distinct_nonblank_normalized_texts": normalized_unique_texts,
            "distinct_texts_collapsed": max(0, raw_unique_texts - normalized_unique_texts),
            "rows_changed_by_diagnostic_normalization": rows_changed_by_normalization,
            "empty_after_normalization_rows": empty_after_normalization,
            "used_only_for_diagnostics": True,
        },
        "duplicate_definitions": duplicate_definitions,
        "duplicate_policy_impacts": policies,
        "interpretation_limits": [
            "Duygu sınıfları yıldız puanından türetilen vekil etiketlerdir; insan anotasyonu değildir.",
            "Dil ve kişisel bilgi göstergeleri hafif sezgisel taramalardır; tam tespit garantisi vermez.",
            "Tam veri kümesindeki sınıf koşullu sözcük istatistikleri özellik seçimi veya model ayarı için kullanılmadı.",
            "Bu görevde TF-IDF, veri bölme, metin temizleme veya model eğitimi yapılmadı.",
        ],
    }


def _ensure_inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise EDAError("Çıktı yolu proje dışına yazamaz.") from None
    return resolved


def _validate_output_file(path: Path, project_root: Path) -> Path:
    root = project_root.resolve()
    if path.is_symlink():
        raise EDAError("Çıktı dosyası sembolik bağlantı; üzerine yazılmadı.")
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise EDAError("Çıktı yolu proje dışına yazamaz.") from None
    if resolved.exists() and not resolved.is_file():
        raise EDAError("Çıktı hedefi normal bir dosya değil.")
    return resolved


def _atomic_write(path: Path, project_root: Path, writer: Any) -> None:
    safe_path = _validate_output_file(path, project_root)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".eda-", suffix=safe_path.suffix, dir=safe_path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        writer(temporary_path)
        os.replace(temporary_path, safe_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_tables(
    analysis: dict[str, Any], metrics_dir: Path, project_root: Path
) -> list[str]:
    rating_rows = analysis["rating_distribution"]
    sentiment_rows = analysis["sentiment_distribution"]
    length_rows = [
        {
            "sentiment": item["sentiment"],
            "review_count": item["row_count"],
            "character_min": item["character_count"]["minimum"],
            "character_median": item["character_count"]["median"],
            "character_mean": item["character_count"]["mean"],
            "character_p90": item["character_count"]["percentiles"]["p90"],
            "word_min": item["word_count"]["minimum"],
            "word_median": item["word_count"]["median"],
            "word_mean": item["word_count"]["mean"],
            "word_p90": item["word_count"]["percentiles"]["p90"],
            "very_short_at_most_5_characters": item["very_short_at_most_5_characters"],
            "very_short_at_most_3_words": item["very_short_at_most_3_words"],
        }
        for item in analysis["review_length"]["by_sentiment"]
    ]
    duplicate_rows = []
    for definition in analysis["duplicate_definitions"]:
        for label in CLASS_ORDER:
            duplicate_rows.append(
                {
                    "definition": definition["definition"],
                    "duplicate_groups": definition["group_count"],
                    "affected_rows": definition["affected_rows"],
                    "redundant_rows_beyond_first": definition["redundant_rows_beyond_first"],
                    "rating_conflict_groups": definition["groups_with_different_ratings"],
                    "sentiment_conflict_groups": definition["groups_with_conflicting_sentiment"],
                    "sentiment": label,
                    "affected_rows_in_class": definition["affected_rows_by_sentiment"][label],
                }
            )
    policy_rows = []
    for policy in analysis["duplicate_policy_impacts"]:
        for label in CLASS_ORDER:
            policy_rows.append(
                {
                    "policy": policy["policy"],
                    "sentiment": label,
                    "original_rows": policy["original_rows_by_sentiment"][label],
                    "removed_rows": policy["removed_rows_by_sentiment"][label],
                    "retained_rows": policy["retained_rows_by_sentiment"][label],
                    "removed_percent": policy["removed_percent_by_sentiment"][label],
                    "removed_total": policy["removed_rows_total"],
                }
            )
    frequency_rows = analysis["products"]["frequency_bins"]

    tables = {
        "eda_rating_distribution.csv": rating_rows,
        "eda_sentiment_distribution.csv": sentiment_rows,
        "eda_review_length_by_sentiment.csv": length_rows,
        "eda_duplicate_definitions.csv": duplicate_rows,
        "eda_duplicate_policy_impact.csv": policy_rows,
        "eda_product_review_frequency.csv": frequency_rows,
    }
    for filename, rows in tables.items():
        output_path = metrics_dir / filename
        _atomic_write(
            output_path,
            project_root,
            lambda temporary_path, rows=rows: pd.DataFrame(rows).to_csv(
                temporary_path, index=False, encoding="utf-8-sig"
            ),
        )
    return list(tables)


def _save_figure(figure: plt.Figure, output_path: Path, project_root: Path) -> None:
    _atomic_write(
        output_path,
        project_root,
        lambda temporary_path: figure.savefig(
            temporary_path, dpi=220, bbox_inches="tight", facecolor="white"
        ),
    )
    plt.close(figure)


def _create_figures(
    frame: pd.DataFrame,
    analysis: dict[str, Any],
    figures_dir: Path,
    project_root: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    paths: list[str] = []

    rating_counts = [item["count"] for item in analysis["rating_distribution"]]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    bars = axis.bar(range(1, 6), rating_counts, color=RATING_COLORS, width=0.68)
    axis.set(title="Yıldız Puanı Dağılımı", xlabel="Yıldız puanı", ylabel="Yorum sayısı")
    axis.set_xticks(range(1, 6), ["1", "2", "3", "4", "5"])
    axis.grid(axis="y", alpha=0.22)
    axis.bar_label(bars, labels=[f"{count:,}".replace(",", ".") for count in rating_counts], padding=3, fontsize=8)
    figure.tight_layout()
    name = "01_yildiz_puani_dagilimi.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)

    class_counts = [
        next(item["count"] for item in analysis["sentiment_distribution"] if item["sentiment"] == label)
        for label in CLASS_ORDER
    ]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    bars = axis.bar(CLASS_ORDER, class_counts, color=[CLASS_COLORS[label] for label in CLASS_ORDER], width=0.64)
    axis.set(title="Duygu Sınıfı Dağılımı", xlabel="Puan kaynaklı duygu sınıfı", ylabel="Yorum sayısı")
    axis.grid(axis="y", alpha=0.22)
    axis.bar_label(bars, labels=[f"{count:,}".replace(",", ".") for count in class_counts], padding=3, fontsize=8)
    figure.tight_layout()
    name = "02_duygu_sinifi_dagilimi.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)

    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for axis, column, title, ylabel in (
        (axes[0], "character_count", "Karakter sayısı", "Karakter"),
        (axes[1], "word_count", "Boşluk tabanlı sözcük sayısı", "Sözcük"),
    ):
        values = [frame.loc[frame["sentiment_label"].eq(label), column].to_numpy() for label in CLASS_ORDER]
        axis.boxplot(values, tick_labels=CLASS_ORDER, showfliers=False, patch_artist=True,
                     boxprops={"facecolor": "#d9e2ec", "alpha": 0.8},
                     medianprops={"color": "#263238", "linewidth": 1.5})
        axis.set(title=title, xlabel="Puan kaynaklı sınıf", ylabel=ylabel)
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("Sınıflara Göre Yorum Uzunluğu", fontsize=14)
    figure.tight_layout()
    name = "03_siniflara_gore_yorum_uzunlugu.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for axis, column, label in (
        (axes[0], "character_count", "Karakter"),
        (axes[1], "word_count", "Boşluk tabanlı sözcük"),
    ):
        values = frame[column].to_numpy()
        positive_values = values[values > 0]
        maximum = max(1, int(positive_values.max())) if positive_values.size else 1
        bins = np.geomspace(1, maximum + 1, 42)
        axis.hist(positive_values, bins=bins, color="#3977a8", alpha=0.82)
        if maximum > 1:
            axis.set_xscale("log")
        axis.set(title=label, xlabel=f"Yorum uzunluğu ({label.lower()}, log ölçeği)", ylabel="Yorum sayısı")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Yorum Uzunluğu Dağılımı", fontsize=14)
    figure.tight_layout()
    name = "04_yorum_uzunlugu_dagilimi.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)

    product_counts = frame.groupby("product_name", sort=False, dropna=False).size().to_numpy()
    maximum = max(1, int(product_counts.max())) if product_counts.size else 1
    bins = np.geomspace(1, maximum + 1, 45)
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.hist(product_counts, bins=bins, color="#6c7f93", alpha=0.88)
    if maximum > 1:
        axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        title="Ürün Başına Yorum Sayısı Dağılımı",
        xlabel="Ürün başına yorum (log ölçeği)",
        ylabel="Ürün sayısı (log ölçeği)",
    )
    axis.grid(alpha=0.2, which="both")
    figure.tight_layout()
    name = "05_urun_basina_yorum_sayisi.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)

    definitions = analysis["duplicate_definitions"]
    tick_labels = [
        "A\nTam satır",
        "B\nHam metin",
        "C\nÜrün + ham",
        "D\nNormalize",
        "E\nÜrün + normalize",
    ]
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    duplicate_metrics = (
        ("redundant_rows_beyond_first", "Fazla yinelenen satır"),
        ("groups_with_different_ratings", "Farklı puanlı grup"),
        ("groups_with_conflicting_sentiment", "Çelişkili duygu grubu"),
    )
    for axis, (key, title) in zip(axes, duplicate_metrics, strict=True):
        values = [item[key] for item in definitions]
        axis.bar(tick_labels, values, color="#526d82", width=0.66)
        axis.set(title=title, xlabel="Tekilleştirme tanımı", ylabel="Sayı")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Tekrarlı ve Çelişkili Kayıtların Analizi", fontsize=14)
    figure.tight_layout()
    name = "06_tekrarlı_ve_celiskili_kayitlar.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)

    policies = analysis["duplicate_policy_impacts"]
    figure, axis = plt.subplots(figsize=(12, 6.2))
    x = np.arange(len(policies))
    width = 0.23
    for index, label in enumerate(CLASS_ORDER):
        values = [policy["removed_percent_by_sentiment"][label] for policy in policies]
        axis.bar(x + (index - 1) * width, values, width, color=CLASS_COLORS[label], label=label)
    policy_labels = [
        "Tam satır\ntekrarı",
        "Tutarlı normalize\nmetinde tek temsilci",
        "Normalize grubu\nbölme",
        "Duygu çelişkisini\nkarantinaya al",
        "Çelişkili grup\nyalnız eğitimde",
    ]
    axis.set_xticks(x, policy_labels, rotation=0, ha="center")
    axis.set(
        title="Alternatif Tekilleştirme Politikalarının Sınıflara Etkisi",
        ylabel="Sınıf içi kayıt kaybı (%)",
        xlabel="Tanısal politika; G03'te uygulanmış değildir",
    )
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.22)
    axis.legend(title="Duygu sınıfı", frameon=False, ncol=3, loc="upper right")
    figure.tight_layout()
    name = "07_tekillestirme_politikalarinin_etkisi.png"
    _save_figure(figure, figures_dir / name, project_root)
    paths.append(name)
    return paths


def _write_json(path: Path, summary: dict[str, Any], project_root: Path) -> None:
    def write(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")

    _atomic_write(path, project_root, write)


def run_eda(
    *,
    project_root: Path | None = None,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    """G02 checksum'ı doğrulanmış CSV üzerinde tanısal EDA üretir."""
    root = (project_root or config.PROJECT_ROOT).resolve()
    dataset = _ensure_inside(dataset_path or root / "data" / "raw" / DATASET_FILENAME, root)
    metrics_dir = _ensure_inside(root / "reports" / "metrics", root)
    figures_dir = _ensure_inside(root / "reports" / "figures" / "eda", root)
    g02_report_path = metrics_dir / REPORT_FILENAME
    summary_path = metrics_dir / "eda_summary.json"

    if not dataset.is_file() or not g02_report_path.is_file():
        raise EDAError("Doğrulanmış ham CSV veya G02 raporu bulunamadı.")
    try:
        g02_report = json.loads(g02_report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise EDAError("G02 doğrulama raporu okunamadı.") from None
    if g02_report.get("validation", {}).get("status") != "passed":
        raise EDAError("G02 raporu CSV doğrulamasının başarılı olduğunu göstermiyor.")

    checksum_before = _sha256_file(dataset)
    expected_checksum = g02_report.get("dataset_file", {}).get("sha256")
    if checksum_before != expected_checksum:
        raise EDAError("Ham CSV SHA-256 değeri G02 raporuyla uyuşmuyor.")

    g02_csv_stats = inspect_csv(dataset)
    if g02_csv_stats["validation"]["status"] != "passed":
        raise EDAError("Ham CSV güncel G02 şema/kalite denetiminden geçmedi.")
    if g02_csv_stats["row_count"] != g02_report["dataset_file"]["row_count"]:
        raise EDAError("Ham CSV satır sayısı G02 raporuyla uyuşmuyor.")

    try:
        source_frame = pd.read_csv(
            dataset,
            encoding=g02_csv_stats["encoding"],
            sep=g02_csv_stats["delimiter"],
            dtype=str,
            keep_default_na=False,
            on_bad_lines="error",
        )
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise EDAError("Ham CSV güvenli biçimde ayrıştırılamadı.") from None

    analysis = analyze_reviews(source_frame)
    if analysis["dataset"]["row_count"] != g02_csv_stats["row_count"]:
        raise EDAError("EDA satır sayısı CSV doğrulamasıyla uyuşmuyor.")

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_names = _create_figures(source_frame.assign(
        sentiment_label=source_frame["review_rating"].astype(int).map(SENTIMENT_LABELS),
        character_count=source_frame["review_body"].str.len(),
        word_count=source_frame["review_body"].map(lambda text: len(text.split())),
    ), analysis, figures_dir, root)
    table_names = _write_tables(analysis, metrics_dir, root)
    summary = {
        "report_schema_version": 1,
        "source": {
            "filename": dataset.name,
            "sha256": checksum_before,
            "g02_verification_report": "reports/metrics/dataset_verification.json",
        },
        **analysis,
        "generated_outputs": {
            "summary": "reports/metrics/eda_summary.json",
            "aggregate_tables": [f"reports/metrics/{name}" for name in table_names],
            "figures": [f"reports/figures/eda/{name}" for name in figure_names],
        },
        "raw_dataset_modified": False,
    }
    _write_json(summary_path, summary, root)
    if _sha256_file(dataset) != checksum_before:
        raise EDAError("EDA işlemi sırasında ham CSV checksum'ı değişti.")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Türkçe ürün yorumları için tanısal EDA üretir.")
    parser.parse_args(argv)
    try:
        summary = run_eda()
    except (EDAError, DatasetAcquisitionError) as error:
        print(f"EDA doğrulaması başarısız: {error}", file=sys.stderr)
        return 2
    print(
        "EDA tamamlandı: "
        f"{summary['dataset']['row_count']} satır, "
        f"{summary['products']['unique_product_count']} ürün; "
        f"{len(summary['generated_outputs']['figures'])} görsel üretildi."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())