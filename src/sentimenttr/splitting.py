"""G06: sınıf-dengeli, text_group_id tabanlı train/validation/test ayrımı."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from sentimenttr import config
from sentimenttr.dataset import SENTIMENT_LABELS, _sha256_file
from sentimenttr.etl import APPLICATION_ID

PIPELINE_NAME = "SentimentTR leakage-safe stratified group split"
SPLIT_SCHEMA_VERSION = 2
PARTITIONS = ("train", "validation", "test")
TARGET_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
CLASS_ORDER = ("Olumsuz", "Nötr", "Olumlu")
N_SPLITS = 20
ALLOCATION_CANDIDATES = 512
SPLIT_SUMMARY_FILENAME = "split_summary.json"
SPLIT_MANIFEST_FILENAME = "split_manifest.csv"
GOLD_MODEL_READY_VIEW = """CREATE VIEW gold_model_ready AS
SELECT review_id, source_row_id, product_name, review_body, clean_text,
       review_rating, sentiment_label, char_len, split, text_group_id,
       has_rating_conflict, has_sentiment_conflict, is_empty_after_preprocessing
FROM silver_reviews"""
GOLD_TEXT_MODEL_INPUT_VIEW = """CREATE VIEW gold_text_model_input AS
SELECT review_id, clean_text, sentiment_label, split, text_group_id
FROM silver_reviews"""


class SplitError(ValueError):
    """Bölme girdisi veya SQLite durumu G06 kurallarını karşılamadığında yükselir."""


def _resolve_inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise SplitError("G06 girdisi/çıktısı proje dışına çıkamaz.") from None
    return resolved


def _class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["sentiment_label"].value_counts()
    return {label: int(counts.get(label, 0)) for label in CLASS_ORDER}


def _percentages(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {label: round(count / total * 100, 4) if total else 0.0 for label, count in counts.items()}


def _validate_gold_frame(frame: pd.DataFrame, expected_classes: dict[str, int]) -> None:
    required = {
        "review_id",
        "source_row_id",
        "clean_text",
        "review_rating",
        "sentiment_label",
        "text_group_id",
        "has_rating_conflict",
        "has_sentiment_conflict",
        "split",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise SplitError("Gold görünümünde zorunlu alan eksik.")
    if frame.empty or frame[["review_id", "source_row_id", "clean_text", "text_group_id"]].isna().any().any():
        raise SplitError("Gold görünümünde boş veri veya zorunlu alan eksik.")
    if frame["review_id"].duplicated().any() or frame["source_row_id"].duplicated().any():
        raise SplitError("Gold review_id/source_row_id benzersiz değil.")
    if frame["clean_text"].eq("").any() or frame["text_group_id"].eq("").any():
        raise SplitError("Gold clean_text veya text_group_id boş olamaz.")
    if not frame["review_rating"].between(1, 5).all():
        raise SplitError("Gold yıldız puanı 1–5 aralığı dışında.")
    mapped = frame["review_rating"].map(SENTIMENT_LABELS)
    if not mapped.equals(frame["sentiment_label"]):
        raise SplitError("Gold sentiment_label puan eşlemesiyle uyuşmuyor.")
    if _class_counts(frame) != expected_classes:
        raise SplitError("Gold sınıf sayıları G05 raporuyla uyuşmuyor.")

    clean_group_counts = frame.groupby("clean_text", sort=False)["text_group_id"].nunique()
    if clean_group_counts.gt(1).any():
        raise SplitError("Aynı clean_text birden fazla text_group_id taşıyor.")
    group_clean_counts = frame.groupby("text_group_id", sort=False)["clean_text"].nunique()
    if group_clean_counts.gt(1).any():
        raise SplitError("Bir text_group_id birden fazla clean_text taşıyor.")

    grouped = frame.groupby("text_group_id", sort=False)
    expected_rating_conflicts = grouped["review_rating"].transform("nunique").gt(1)
    expected_sentiment_conflicts = grouped["sentiment_label"].transform("nunique").gt(1)
    if not expected_rating_conflicts.equals(frame["has_rating_conflict"].astype(bool)):
        raise SplitError("rating conflict bayrakları text_group_id içeriğiyle uyuşmuyor.")
    if not expected_sentiment_conflicts.equals(frame["has_sentiment_conflict"].astype(bool)):
        raise SplitError("sentiment conflict bayrakları text_group_id içeriğiyle uyuşmuyor.")


def build_group_assignments(
    frame: pd.DataFrame,
    *,
    seed: int = config.RANDOM_SEED,
    allocation_candidates: int = ALLOCATION_CANDIDATES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Karışık etiketli grupları bölmeden sınıf/satır dağılımına göre ayırır."""
    if allocation_candidates < 1:
        raise SplitError("Aday bölme sayısı pozitif olmalıdır.")
    if frame["text_group_id"].nunique() < N_SPLITS:
        raise SplitError("20 katlı group-stratified bölme için yeterli grup yok.")
    if set(frame["sentiment_label"].unique()) != set(CLASS_ORDER):
        raise SplitError("Bölme girdisinde üç duygu sınıfının tamamı bulunmalıdır.")

    ordered = frame.sort_values("review_id", kind="mergesort").reset_index(drop=True).copy()
    labels = ordered["sentiment_label"].astype(str)
    groups = ordered["text_group_id"].astype(str)
    fold_ids = np.full(len(ordered), -1, dtype=np.int16)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    dummy_features = np.zeros((len(ordered), 1), dtype=np.uint8)
    for fold_id, (_, held_out_indices) in enumerate(
        splitter.split(dummy_features, labels, groups=groups)
    ):
        fold_ids[held_out_indices] = fold_id
    if np.any(fold_ids < 0):
        raise SplitError("StratifiedGroupKFold tüm kayıtları katlara atamadı.")

    fold_counts = (
        pd.crosstab(fold_ids, labels)
        .reindex(index=range(N_SPLITS), columns=CLASS_ORDER, fill_value=0)
        .to_numpy(dtype=np.int64)
    )
    group_frame = ordered[["text_group_id", "has_sentiment_conflict"]].copy()
    group_frame["fold_id"] = fold_ids
    per_group = group_frame.groupby("text_group_id", sort=False).agg(
        fold_count=("fold_id", "nunique"),
        fold_id=("fold_id", "first"),
        sentiment_conflict=("has_sentiment_conflict", "max"),
        record_count=("fold_id", "size"),
    )
    if per_group["fold_count"].gt(1).any():
        raise SplitError("StratifiedGroupKFold bir text_group_id grubunu farklı katlara böldü.")
    per_group["conflict_records"] = per_group["record_count"].where(
        per_group["sentiment_conflict"].astype(bool), 0
    )
    conflict_by_fold = per_group.groupby("fold_id", sort=False).agg(
        conflict_groups=("sentiment_conflict", "sum"),
        conflict_records=("conflict_records", "sum"),
    ).reindex(range(N_SPLITS), fill_value=0)

    all_class_counts = np.array([int(labels.eq(label).sum()) for label in CLASS_ORDER], dtype=np.int64)
    all_class_proportions = all_class_counts / len(ordered)
    total_conflict_groups = int(per_group["sentiment_conflict"].sum())
    total_conflict_records = int(
        per_group.loc[per_group["sentiment_conflict"].astype(bool), "record_count"].sum()
    )
    random_generator = np.random.default_rng(seed)
    best_candidate: dict[str, Any] | None = None

    for candidate_id in range(allocation_candidates):
        order = random_generator.permutation(N_SPLITS)
        partition_folds = {
            "train": order[:14],
            "validation": order[14:17],
            "test": order[17:],
        }
        partition_counts = np.vstack([fold_counts[partition_folds[name]].sum(axis=0) for name in PARTITIONS])
        partition_sizes = partition_counts.sum(axis=1)
        if np.any(partition_sizes == 0) or np.any(partition_counts == 0):
            continue

        size_deviations = np.abs(
            partition_sizes / len(ordered) - np.array([TARGET_FRACTIONS[name] for name in PARTITIONS])
        ) * 100
        class_deviations = np.abs(
            partition_counts / partition_sizes[:, None] - all_class_proportions[None, :]
        ) * 100
        conflict_group_counts = np.array(
            [conflict_by_fold.loc[partition_folds[name], "conflict_groups"].sum() for name in PARTITIONS],
            dtype=np.float64,
        )
        conflict_record_counts = np.array(
            [conflict_by_fold.loc[partition_folds[name], "conflict_records"].sum() for name in PARTITIONS],
            dtype=np.float64,
        )
        conflict_group_deviations = (
            np.abs(conflict_group_counts / total_conflict_groups - np.array([TARGET_FRACTIONS[name] for name in PARTITIONS])) * 100
            if total_conflict_groups
            else np.zeros(len(PARTITIONS))
        )
        conflict_record_deviations = (
            np.abs(conflict_record_counts / total_conflict_records - np.array([TARGET_FRACTIONS[name] for name in PARTITIONS])) * 100
            if total_conflict_records
            else np.zeros(len(PARTITIONS))
        )
        score = float(
            np.square(size_deviations).sum()
            + np.square(class_deviations).sum()
            + 0.05 * np.square(conflict_group_deviations).sum()
            + 0.05 * np.square(conflict_record_deviations).sum()
        )
        if best_candidate is None or score < best_candidate["score"]:
            best_candidate = {
                "score": score,
                "candidate_id": candidate_id,
                "partition_folds": partition_folds,
                "counts": partition_counts,
                "sizes": partition_sizes,
                "size_deviations": size_deviations,
                "class_deviations": class_deviations,
            }

    if best_candidate is None:
        raise SplitError("Aday group katları her bölümde tüm sınıfları temsil edemedi.")

    fold_to_split = {
        int(fold): partition
        for partition, folds in best_candidate["partition_folds"].items()
        for fold in folds
    }
    assignments = np.array([fold_to_split[int(fold)] for fold in fold_ids], dtype=object)
    ordered["split"] = assignments
    _validate_partition_integrity(frame, ordered)
    details = {
        "random_seed": int(seed),
        "splitter": "sklearn.model_selection.StratifiedGroupKFold",
        "stratified_group_folds": N_SPLITS,
        "folds_combined": {name: int(len(folds)) for name, folds in best_candidate["partition_folds"].items()},
        "allocation_candidates_evaluated": int(allocation_candidates),
        "selected_candidate_index": int(best_candidate["candidate_id"]),
        "candidate_score": round(float(best_candidate["score"]), 8),
    }
    return ordered, details


def _validate_partition_integrity(original: pd.DataFrame, split_frame: pd.DataFrame) -> dict[str, bool]:
    if len(original) != len(split_frame):
        raise SplitError("Bölme sırasında kayıt sayısı değişti.")
    if split_frame["review_id"].duplicated().any() or split_frame["source_row_id"].duplicated().any():
        raise SplitError("Bölme sonrasında review_id/source_row_id tekrarlandı.")
    if split_frame["split"].isna().any() or not set(split_frame["split"].unique()).issubset(PARTITIONS):
        raise SplitError("Bölme ataması eksik veya geçersiz.")
    if set(split_frame["review_id"]) != set(original["review_id"]):
        raise SplitError("Bölüm birleşimi review_id evreniyle uyuşmuyor.")
    if split_frame.groupby("text_group_id", sort=False)["split"].nunique().gt(1).any():
        raise SplitError("text_group_id farklı bölümlere sızdı.")
    if split_frame.groupby("clean_text", sort=False)["split"].nunique().gt(1).any():
        raise SplitError("Aynı clean_text farklı bölümlere sızdı.")
    if _class_counts(split_frame) != _class_counts(original):
        raise SplitError("Bölme sınıf etiketlerini değiştirdi.")
    original_flags = original.set_index("review_id")[
        ["has_rating_conflict", "has_sentiment_conflict"]
    ].sort_index()
    split_flags = split_frame.set_index("review_id")[
        ["has_rating_conflict", "has_sentiment_conflict"]
    ].sort_index()
    if not original_flags.equals(split_flags):
        raise SplitError("Bölme G04 çelişki bayraklarını değiştirdi.")
    def _no_cross_partition_overlap(column: str) -> bool:
        values = [set(split_frame.loc[split_frame["split"].eq(name), column]) for name in PARTITIONS]
        return not (values[0] & values[1] or values[0] & values[2] or values[1] & values[2])

    overlap_flags = {
        f"no_{column}_overlap": _no_cross_partition_overlap(column)
        for column in ("review_id", "source_row_id", "text_group_id", "clean_text")
    }
    if not all(overlap_flags.values()):
        raise SplitError("Bölümler arası kimlik/metin çakışması bulundu.")
    return {
        **overlap_flags,
        "no_missing_or_invalid_split": True,
        "complete_record_union": True,
        "all_classes_present_in_all_partitions": all(
            set(_class_counts(split_frame.loc[split_frame["split"].eq(name)])) == set(CLASS_ORDER)
            and all(value > 0 for value in _class_counts(split_frame.loc[split_frame["split"].eq(name)]).values())
            for name in PARTITIONS
        ),
        "labels_and_conflict_flags_preserved": True,
    }


def _partition_report(frame: pd.DataFrame, target_fractions: dict[str, float]) -> dict[str, Any]:
    total = len(frame)
    full_counts = _class_counts(frame)
    full_percentages = {label: count / total * 100 for label, count in full_counts.items()}
    result: dict[str, Any] = {}
    for partition in PARTITIONS:
        subset = frame.loc[frame["split"].eq(partition)]
        class_counts = _class_counts(subset)
        class_percentages = {label: class_counts[label] / len(subset) * 100 for label in CLASS_ORDER}
        conflict_rows = subset.loc[subset["has_sentiment_conflict"].astype(bool)]
        rating_rows = subset.loc[subset["has_rating_conflict"].astype(bool)]
        conflict_groups = conflict_rows["text_group_id"].nunique()
        rating_groups = rating_rows["text_group_id"].nunique()
        result[partition] = {
            "record_count": int(len(subset)),
            "percentage": round(len(subset) / total * 100, 4) if total else 0.0,
            "target_percentage": round(target_fractions[partition] * 100, 4),
            "target_size_deviation_percentage_points": round(
                abs(len(subset) / total - target_fractions[partition]) * 100, 4
            ) if total else 0.0,
            "unique_text_group_count": int(subset["text_group_id"].nunique()),
            "class_counts": class_counts,
            "class_percentages": {label: round(value, 4) for label, value in class_percentages.items()},
            "class_deviation_from_full_percentage_points": {
                label: round(abs(class_percentages[label] - full_percentages[label]), 4)
                for label in CLASS_ORDER
            },
            "rating_conflict_group_count": int(rating_groups),
            "rating_conflict_record_count": int(len(rating_rows)),
            "sentiment_conflict_group_count": int(conflict_groups),
            "sentiment_conflict_record_count": int(len(conflict_rows)),
            "sentiment_conflict_records_by_class": {
                label: int(conflict_rows["sentiment_label"].eq(label).sum()) for label in CLASS_ORDER
            },
        }
    return result


def _fingerprint(frame: pd.DataFrame, columns: list[str]) -> str:
    ordered = frame.loc[:, columns].astype(str).sort_values("review_id", kind="mergesort")
    canonical = ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _read_report(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise SplitError(f"{description} raporu okunamadı.") from None
    if not isinstance(value, dict):
        raise SplitError(f"{description} rapor biçimi geçersiz.")
    return value


def _migrate_split_schema(connection: sqlite3.Connection) -> None:
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    application_id = int(connection.execute("PRAGMA application_id").fetchone()[0])
    if application_id != APPLICATION_ID:
        raise SplitError("SQLite application_id SentimentTR ile uyuşmuyor.")
    if version not in (1, SPLIT_SCHEMA_VERSION):
        raise SplitError(f"Desteklenmeyen SQLite şema sürümü: {version}.")

    metadata = dict(connection.execute("SELECT key, value FROM etl_metadata").fetchall())
    if metadata.get("project_identity") != "SentimentTR":
        raise SplitError("Veritabanı SentimentTR G05 veritabanı olarak tanınmıyor.")

    columns = {row[1] for row in connection.execute("PRAGMA table_info(silver_reviews)")}
    if "split" not in columns:
        if version != 1:
            raise SplitError("G06 split sütunu şema v2’de eksik.")
        connection.execute(
            "ALTER TABLE silver_reviews ADD COLUMN split TEXT "
            "CHECK (split IS NULL OR split IN ('train', 'validation', 'test'))"
        )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_silver_split ON silver_reviews(split)")
    connection.execute("DROP VIEW IF EXISTS gold_text_model_input")
    connection.execute("DROP VIEW IF EXISTS gold_model_ready")
    connection.execute(GOLD_MODEL_READY_VIEW)
    connection.execute(GOLD_TEXT_MODEL_INPUT_VIEW)
    connection.execute("PRAGMA user_version = 2")
    connection.execute(
        "INSERT INTO etl_metadata(key, value) VALUES('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(SPLIT_SCHEMA_VERSION),),
    )


def _assert_complete_splits(connection: sqlite3.Connection) -> int:
    try:
        total, unassigned, invalid = connection.execute(
            "SELECT COUNT(*), SUM(split IS NULL), "
            "SUM(CASE WHEN split NOT IN ('train','validation','test') THEN 1 ELSE 0 END) "
            "FROM gold_model_ready"
        ).fetchone()
    except sqlite3.Error as error:
        raise SplitError("Gold bölme alanı bulunamadı; G05 şemasını yeniden üretin.") from error
    if not total or unassigned or invalid:
        raise SplitError("Eğitim için bütün Gold kayıtlarının geçerli split ataması olmalıdır.")
    return int(total)


def require_complete_splits(connection: sqlite3.Connection) -> int:
    """G07+ eğitim kodlarının eksik/NULL split ile başlamasını engelleyen guard."""
    return _assert_complete_splits(connection)


def _atomic_write(path: Path, root: Path, writer: Any) -> None:
    if path.is_symlink():
        raise SplitError("G06 çıktısı sembolik bağlantı olamaz.")
    target = _resolve_inside(path, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".g06-", suffix=target.suffix, dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_manifest_target(path: Path, manifest: pd.DataFrame) -> bool:
    if path.is_symlink():
        raise SplitError("G06 manifest sembolik bağlantı olamaz.")
    if not path.exists():
        return False
    try:
        existing = pd.read_csv(path, dtype=str)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise SplitError("Mevcut split manifest okunamadı; üzerine yazılmadı.") from None
    columns = ["review_id", "source_row_id", "text_group_id", "split"]
    expected = manifest[columns].astype(str).sort_values("review_id", kind="mergesort").reset_index(drop=True)
    actual = existing.reindex(columns=columns).astype(str).sort_values("review_id", kind="mergesort").reset_index(drop=True)
    if not actual.equals(expected):
        raise SplitError("Mevcut G06 manifest atamalarla uyuşmuyor; üzerine yazılmadı.")
    return True


def _validate_summary_target(path: Path) -> None:
    if path.is_symlink():
        raise SplitError("G06 özeti sembolik bağlantı olamaz.")
    if not path.exists():
        return
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise SplitError("Mevcut split_summary.json okunamadı; üzerine yazılmadı.") from None
    if not isinstance(existing, dict) or existing.get("pipeline") != PIPELINE_NAME:
        raise SplitError("Mevcut split özeti G06 raporu değil; üzerine yazılmadı.")


def run_splitting(
    *,
    project_root: Path | None = None,
    seed: int = config.RANDOM_SEED,
    allocation_candidates: int = ALLOCATION_CANDIDATES,
) -> dict[str, Any]:
    """Gold kayıtlarını deterministik grup/sınıf korumalı bölümlere atar ve SQLite’a yazar."""
    started = time.perf_counter()
    root = (project_root or config.PROJECT_ROOT).resolve()
    database_path = _resolve_inside(root / "data" / "database" / "reviews.db", root)
    raw_path = _resolve_inside(root / "data" / "raw" / "trendyol.csv", root)
    processed_path = _resolve_inside(root / "data" / "processed" / "reviews_cleaned.csv", root)
    g02_path = _resolve_inside(root / "reports" / "metrics" / "dataset_verification.json", root)
    g04_path = _resolve_inside(root / "reports" / "metrics" / "preprocessing_summary.json", root)
    g05_path = _resolve_inside(root / "reports" / "metrics" / "etl_summary.json", root)
    summary_path = _resolve_inside(root / "reports" / "metrics" / SPLIT_SUMMARY_FILENAME, root)
    manifest_path = _resolve_inside(root / "data" / "processed" / SPLIT_MANIFEST_FILENAME, root)
    if not database_path.is_file():
        raise SplitError("G05 SQLite veritabanı bulunamadı.")

    g02 = _read_report(g02_path, "G02")
    g04 = _read_report(g04_path, "G04")
    g05 = _read_report(g05_path, "G05")
    raw_hash = _sha256_file(raw_path)
    processed_hash = _sha256_file(processed_path)
    if raw_hash != g02.get("dataset_file", {}).get("sha256"):
        raise SplitError("Ham CSV SHA-256 G02 raporuyla uyuşmuyor.")
    if raw_hash != g05.get("source", {}).get("raw_sha256"):
        raise SplitError("SQLite kaynak SHA-256 G05 raporuyla uyuşmuyor.")
    if processed_hash != g05.get("source", {}).get("processed_sha256"):
        raise SplitError("G04 processed CSV SHA-256 G05 raporuyla uyuşmuyor.")

    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        metadata = dict(connection.execute("SELECT key, value FROM etl_metadata").fetchall())
        if metadata.get("project_identity") != "SentimentTR":
            raise SplitError("SQLite veritabanı SentimentTR G05 veritabanı olarak tanınmıyor.")
        if metadata.get("source_sha256") != raw_hash or metadata.get("processed_dataset_sha256") != processed_hash:
            raise SplitError("G05 DB metaverisi mevcut G02/G04 dosyalarıyla uyuşmuyor.")
        try:
            frame = pd.read_sql_query(
                """SELECT review_id, source_row_id, product_name, clean_text,
                          review_rating, sentiment_label, text_group_id,
                          has_rating_conflict, has_sentiment_conflict, split
                   FROM gold_model_ready""",
                connection,
            )
        except (sqlite3.Error, pd.errors.DatabaseError) as error:
            raise SplitError("G05 Gold görünümü gerekli split/grup alanlarını sunmuyor.") from error

        expected_classes = g05.get("bronze_silver_gold", {}).get("class_counts")
        if not isinstance(expected_classes, dict):
            raise SplitError("G05 aggregate raporunda sınıf sayıları yok.")
        _validate_gold_frame(frame, expected_classes)
        if len(frame) != g05.get("bronze_silver_gold", {}).get("gold_model_ready_record_count"):
            raise SplitError("Gold satır sayısı G05 raporuyla uyuşmuyor.")
        split_values = frame["split"]
        if split_values.notna().any() and split_values.isna().any():
            raise SplitError("DB’de kısmi split ataması var; otomatik üzerine yazılmadı.")
        if split_values.notna().any() and not split_values.isin(PARTITIONS).all():
            raise SplitError("DB’de geçersiz split etiketi var.")

        dataset_fingerprint = _fingerprint(
            frame,
            ["review_id", "source_row_id", "text_group_id", "review_rating", "sentiment_label"],
        )
        split_frame, algorithm_details = build_group_assignments(
            frame,
            seed=seed,
            allocation_candidates=allocation_candidates,
        )
        integrity_flags = _validate_partition_integrity(frame, split_frame)
        partition_summary = _partition_report(split_frame, TARGET_FRACTIONS)
        size_deviations = [
            partition_summary[name]["target_size_deviation_percentage_points"]
            for name in PARTITIONS
        ]
        class_deviations = [
            deviation
            for name in PARTITIONS
            for deviation in partition_summary[name]["class_deviation_from_full_percentage_points"].values()
        ]
        quality_targets = {
            "partition_size_deviation_below_0_5_pp": all(value < 0.5 for value in size_deviations),
            "per_class_deviation_below_0_5_pp": all(value < 0.5 for value in class_deviations),
        }
        if not integrity_flags["all_classes_present_in_all_partitions"]:
            raise SplitError("Her split bölümünde üç sınıfın tamamı temsil edilmiyor.")

        assignment_columns = ["review_id", "source_row_id", "text_group_id", "split"]
        manifest = split_frame[assignment_columns].sort_values("source_row_id", kind="mergesort").reset_index(drop=True)
        assignment_fingerprint = _fingerprint(
            split_frame,
            ["review_id", "source_row_id", "text_group_id", "split"],
        )
        existing_assignment_fingerprint = metadata.get("g06_assignment_fingerprint")
        existing_splits = split_values.notna().all()
        if existing_splits:
            old = frame[["review_id", "split"]].sort_values("review_id", kind="mergesort").reset_index(drop=True)
            new = split_frame[["review_id", "split"]].sort_values("review_id", kind="mergesort").reset_index(drop=True)
            if not old.equals(new):
                raise SplitError("Mevcut tamamlanmış bölme farklı; dondurulmuş test atamaları değiştirilmedi.")
            if existing_assignment_fingerprint and existing_assignment_fingerprint != assignment_fingerprint:
                raise SplitError("SQLite assignment fingerprint mevcut atamalarla uyuşmuyor.")

        summary = {
            "pipeline": PIPELINE_NAME,
            "report_schema_version": 1,
            "split_version": 1,
            "algorithm": "StratifiedGroupKFold, 20 kat; 14/3/3 katı train/validation/test olarak birleştirme",
            "random_seed": int(seed),
            "target_fractions": TARGET_FRACTIONS,
            "group_key": "text_group_id",
            "mixed_label_groups_stratified_by_actual_record_class_counts": True,
            "dataset_fingerprint": dataset_fingerprint,
            "assignment_fingerprint": assignment_fingerprint,
            "candidate_search": algorithm_details,
            "record_count": len(split_frame),
            "class_counts": _class_counts(split_frame),
            "partitions": partition_summary,
            "quality_targets": quality_targets,
            "leakage_checks": integrity_flags,
            "limitations": [
                "Aynı clean_text/text_group_id gruplarının bölümler arası sızıntısı engellendi.",
                "Anlamsal/yakın kopyalar bu işlemde aranmadı.",
                "G05 ETL veritabanını yeniden kurduğu için split atamalarını sıfırlar; G05 sonrası G06 yeniden çalıştırılmalıdır.",
                "G07 ve sonraki eğitim komutları require_complete_splits korumasını çağırmalıdır.",
            ],
        }

        _validate_manifest_target(manifest_path, manifest)
        _validate_summary_target(summary_path)

        connection.execute("BEGIN IMMEDIATE")
        try:
            _migrate_split_schema(connection)
            total_in_db, null_in_db = connection.execute(
                "SELECT COUNT(*), SUM(split IS NULL) FROM silver_reviews"
            ).fetchone()
            if int(total_in_db) != len(split_frame):
                raise SplitError("SQLite Silver satır sayısı bölme girdisiyle değişti.")
            if existing_splits and int(null_in_db or 0) != 0:
                raise SplitError("Bölme idempotency kontrolünde beklenmeyen NULL atama var.")
            if not existing_splits and int(null_in_db or 0) != len(split_frame):
                raise SplitError("Bölme öncesi SQLite split değerleri tamamen NULL değil.")

            if not existing_splits:
                connection.execute(
                    "CREATE TEMP TABLE g06_split_stage (review_id TEXT PRIMARY KEY, split TEXT NOT NULL "
                    "CHECK (split IN ('train','validation','test')))"
                )
                connection.executemany(
                    "INSERT INTO g06_split_stage(review_id, split) VALUES (?, ?)",
                    split_frame[["review_id", "split"]].itertuples(index=False, name=None),
                )
                staged_count = int(connection.execute("SELECT COUNT(*) FROM g06_split_stage").fetchone()[0])
                missing_staged = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM silver_reviews s LEFT JOIN g06_split_stage t USING (review_id) "
                        "WHERE t.review_id IS NULL"
                    ).fetchone()[0]
                )
                if staged_count != len(split_frame) or missing_staged:
                    raise SplitError("Split staging Silver satır evreniyle uyuşmuyor.")
                connection.execute(
                    "UPDATE silver_reviews SET split = "
                    "(SELECT split FROM g06_split_stage WHERE g06_split_stage.review_id = silver_reviews.review_id)"
                )
                connection.execute("DROP TABLE g06_split_stage")

            connection.execute(
                "INSERT INTO etl_metadata(key, value) VALUES('g06_random_seed', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(seed),),
            )
            connection.execute(
                "INSERT INTO etl_metadata(key, value) VALUES('g06_dataset_fingerprint', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (dataset_fingerprint,),
            )
            connection.execute(
                "INSERT INTO etl_metadata(key, value) VALUES('g06_assignment_fingerprint', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (assignment_fingerprint,),
            )
            connection.execute(
                "INSERT INTO etl_metadata(key, value) VALUES('g06_algorithm', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (summary["algorithm"],),
            )

            unassigned_count = _assert_complete_splits(connection)
            if unassigned_count != len(split_frame):
                raise SplitError("Tamamlanmış split toplamı Gold satır sayısına eşit değil.")
            for group_column in ("text_group_id", "clean_text"):
                overlap = int(
                    connection.execute(
                        f"SELECT COUNT(*) FROM (SELECT {group_column} FROM silver_reviews "
                        f"GROUP BY {group_column} HAVING COUNT(DISTINCT split) > 1)"
                    ).fetchone()[0]
                )
                if overlap:
                    raise SplitError(f"{group_column} bölümler arasında çakışıyor.")
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
            if integrity != "ok" or foreign_key_errors:
                raise SplitError("G06 sonrası SQLite bütünlük/yabancı anahtar denetimi başarısız.")
            connection.commit()
        except Exception:
            connection.rollback()
            raise

        summary["database_validation"] = {
            "schema_version": int(connection.execute("PRAGMA user_version").fetchone()[0]),
            "integrity_check": integrity,
            "foreign_key_errors": len(foreign_key_errors),
            "complete_gold_assignments": unassigned_count,
        }
        summary["execution_seconds"] = round(time.perf_counter() - started, 3)

        manifest_columns = assignment_columns
        def write_manifest(temporary: Path) -> None:
            manifest.to_csv(temporary, columns=manifest_columns, index=False, encoding="utf-8", lineterminator="\n")
        def write_summary(temporary: Path) -> None:
            with temporary.open("w", encoding="utf-8", newline="\n") as file:
                json.dump(summary, file, ensure_ascii=False, indent=2, sort_keys=True)
                file.write("\n")
        if not manifest_path.exists():
            _atomic_write(manifest_path, root, write_manifest)
        _atomic_write(summary_path, root, write_summary)
        return summary
    except sqlite3.Error as error:
        raise SplitError("SQLite G06 işlemi başarısız; işlem geri alındı.") from error
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentimentTR leakage-safe train/validation/test bölmesi.")
    parser.parse_args(argv)
    started = time.perf_counter()
    try:
        result = run_splitting()
    except (SplitError, OSError, sqlite3.Error) as error:
        print(f"G06 bölmesi başarısız: {error}", file=sys.stderr)
        return 2
    counts = {name: result["partitions"][name]["record_count"] for name in PARTITIONS}
    print(
        "G06 tamamlandı: "
        f"train {counts['train']:,}, validation {counts['validation']:,}, test {counts['test']:,}; "
        f"fingerprint {result['assignment_fingerprint'][:16]}…; "
        f"süre {time.perf_counter() - started:.2f} sn."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
