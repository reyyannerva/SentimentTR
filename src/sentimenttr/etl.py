"""G05: yeniden üretilebilir Bronze/Silver/Gold SQLite ETL."""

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

import pandas as pd

from sentimenttr import config
from sentimenttr.dataset import DATASET_FILENAME, SENTIMENT_LABELS, _sha256_file
from sentimenttr.preprocessing import _text_group_id

DATABASE_FILENAME = "reviews.db"
SUMMARY_FILENAME = "etl_summary.json"
PIPELINE_NAME = "SentimentTR Bronze-Silver-Gold ETL"
APPLICATION_ID = 1397642322
SCHEMA_VERSION = 2
CLASS_ORDER = ("Olumsuz", "Nötr", "Olumlu")
BRONZE_COLUMNS = ("source_row_id", "product_name", "review_body", "review_rating")
SILVER_COLUMNS = (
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
)


class ETLError(ValueError):
    """Girdi, hedef veritabanı veya bütünlük denetimi başarısız."""


def _resolve_inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise ETLError("Girdi/çıktı yolu proje dışına çıkamaz.") from None
    return resolved


def _file_sha256(path: Path) -> str:
    return _sha256_file(path)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise ETLError(f"{label} JSON raporu okunamadı.") from None
    if not isinstance(value, dict):
        raise ETLError(f"{label} JSON raporunun kökü nesne olmalıdır.")
    return value


def _validate_existing_database(path: Path) -> None:
    if path.is_symlink():
        raise ETLError("Hedef veritabanı sembolik bağlantı; üzerine yazılmadı.")
    if not path.exists():
        return
    connection: sqlite3.Connection | None = None
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
        user_version = connection.execute("PRAGMA user_version").fetchone()[0]
        row = connection.execute(
            "SELECT value FROM etl_metadata WHERE key = 'project_identity'"
        ).fetchone()
    except sqlite3.Error:
        raise ETLError("Mevcut veritabanı SentimentTR G05 veritabanı olarak tanınmadı; üzerine yazılmadı.") from None
    finally:
        if connection is not None:
            connection.close()
    if application_id != APPLICATION_ID or user_version != SCHEMA_VERSION or row != ("SentimentTR",):
        raise ETLError("Hedefte başka veya farklı şemalı veritabanı var; üzerine yazılmadı.")


def _validate_summary_target(path: Path) -> None:
    if path.is_symlink():
        raise ETLError("ETL raporu sembolik bağlantı olamaz.")
    if not path.exists():
        return
    existing = _read_json(path, "Mevcut ETL")
    if existing.get("pipeline") != PIPELINE_NAME or existing.get("schema_version") != SCHEMA_VERSION:
        raise ETLError("Mevcut rapor G05 raporu değil; üzerine yazılmadı.")


def _read_source_frame(path: Path, expected_columns: tuple[str, ...]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False, on_bad_lines="error")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise ETLError("CSV güvenli biçimde okunamadı.") from None
    if tuple(frame.columns) != expected_columns:
        raise ETLError(f"CSV sütun şeması beklenenden farklı: {path.name}.")
    return frame


def _class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["sentiment_label"].value_counts()
    return {label: int(counts.get(label, 0)) for label in CLASS_ORDER}


def _validate_inputs(
    raw_frame: pd.DataFrame,
    silver_frame: pd.DataFrame,
    g02_report: dict[str, Any],
    g04_report: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = raw_frame.copy(deep=True)
    silver = silver_frame.copy(deep=True)
    raw["source_row_id"] = range(1, len(raw) + 1)

    try:
        raw["review_rating"] = pd.to_numeric(raw["review_rating"], errors="raise").astype("int64")
        silver["review_rating"] = pd.to_numeric(silver["review_rating"], errors="raise").astype("int64")
        for column in ("source_row_id", "raw_char_len", "char_len"):
            silver[column] = pd.to_numeric(silver[column], errors="raise").astype("int64")
    except (ValueError, TypeError, OverflowError):
        raise ETLError("Puan veya sayısal G04 alanı geçersiz.") from None

    bool_columns = (
        "has_rating_conflict",
        "has_sentiment_conflict",
        "is_empty_after_preprocessing",
    )
    for column in bool_columns:
        normalized = silver[column].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
        if normalized.isna().any():
            raise ETLError(f"G04 kalite bayrağı geçersiz: {column}.")
        silver[column] = normalized.astype("int64")

    if not raw["review_rating"].between(1, 5).all() or not silver["review_rating"].between(1, 5).all():
        raise ETLError("1–5 aralığı dışında yıldız puanı bulundu.")
    expected_labels = silver["review_rating"].map(SENTIMENT_LABELS)
    if not expected_labels.equals(silver["sentiment_label"]):
        raise ETLError("G04 sentiment_label puan eşlemesiyle uyuşmuyor.")
    if silver[list(SILVER_COLUMNS)].isna().any().any():
        raise ETLError("G04 ara verisinde beklenmeyen eksik değer var.")
    if silver["clean_text"].eq("").any():
        raise ETLError("Model-ready Silver verisinde boş clean_text var.")
    if silver["review_id"].duplicated().any() or silver["source_row_id"].duplicated().any():
        raise ETLError("Silver review_id/source_row_id benzersiz değil.")
    if silver["text_group_id"].eq("").any():
        raise ETLError("text_group_id boş olamaz.")
    if not silver["raw_char_len"].eq(silver["review_body"].str.len()).all():
        raise ETLError("raw_char_len G04 review_body uzunluğuyla uyuşmuyor.")
    if not silver["char_len"].eq(silver["clean_text"].str.len()).all():
        raise ETLError("char_len G04 clean_text uzunluğuyla uyuşmuyor.")
    if not silver["is_empty_after_preprocessing"].eq(silver["clean_text"].eq("").astype("int64")).all():
        raise ETLError("Boş temiz metin kalite bayrağı clean_text ile uyuşmuyor.")
    if silver.duplicated(subset=["product_name", "review_rating", "review_body"]).any():
        raise ETLError("Silver içinde G04 tarafından kaldırılması gereken tam tekrar var.")

    group_consistency = silver.groupby("clean_text", sort=False)["text_group_id"].nunique()
    if group_consistency.gt(1).any():
        raise ETLError("Aynı clean_text farklı text_group_id değerlerine sahip.")
    grouped_text = silver.groupby("text_group_id", sort=False)
    expected_rating_conflicts = grouped_text["review_rating"].transform("nunique").gt(1).astype("int64")
    expected_sentiment_conflicts = grouped_text["sentiment_label"].transform("nunique").gt(1).astype("int64")
    if not expected_rating_conflicts.equals(silver["has_rating_conflict"]):
        raise ETLError("has_rating_conflict G04 text_group_id değerleriyle uyuşmuyor.")
    if not expected_sentiment_conflicts.equals(silver["has_sentiment_conflict"]):
        raise ETLError("has_sentiment_conflict G04 text_group_id değerleriyle uyuşmuyor.")
    group_ids = {
        text: _text_group_id(text) for text in silver["clean_text"].drop_duplicates()
    }
    if not silver["text_group_id"].eq(silver["clean_text"].map(group_ids)).all():
        raise ETLError("text_group_id G04 SHA-256 tanımıyla uyuşmuyor.")

    source_index = raw.set_index("source_row_id")
    source_rows = source_index.reindex(silver["source_row_id"])
    if source_rows["review_body"].isna().any():
        raise ETLError("Silver source_row_id için Bronze kaydı bulunamadı.")
    if not source_rows["product_name"].reset_index(drop=True).equals(
        silver["product_name"].reset_index(drop=True)
    ):
        raise ETLError("Silver product_name Bronze kaydıyla uyuşmuyor.")
    if not source_rows["review_body"].reset_index(drop=True).equals(
        silver["review_body"].reset_index(drop=True)
    ):
        raise ETLError("Silver review_body Bronze kaydıyla uyuşmuyor.")
    if not source_rows["review_rating"].astype("int64").reset_index(drop=True).equals(
        silver["review_rating"].reset_index(drop=True)
    ):
        raise ETLError("Silver review_rating Bronze kaydıyla uyuşmuyor.")

    g02_rows = g02_report.get("dataset_file", {}).get("row_count")
    g04_rows = g04_report.get("final_retained_row_count")
    removed = g04_report.get("exact_duplicate_rows_removed")
    if len(raw) != g02_rows or len(silver) != g04_rows or len(raw) - len(silver) != removed:
        raise ETLError("G02/G04 satır muhasebesi uyuşmuyor.")
    if _class_counts(silver) != g04_report.get("final_class_counts"):
        raise ETLError("Silver sınıf sayıları G04 raporuyla uyuşmuyor.")
    if int(g04_report.get("other_rows_removed", -1)) != 0:
        raise ETLError("G04’te beklenmeyen ek kayıt kaybı raporlanmış.")
    return raw, silver


def _bulk_insert(connection: sqlite3.Connection, raw: pd.DataFrame, silver: pd.DataFrame) -> None:
    connection.executemany(
        "INSERT INTO bronze_reviews (source_row_id, product_name, review_body, review_rating) VALUES (?, ?, ?, ?)",
        (
            (int(row.source_row_id), str(row.product_name), str(row.review_body), int(row.review_rating))
            for row in raw.itertuples(index=False)
        ),
    )
    connection.executemany(
        """INSERT INTO silver_reviews (
            review_id, source_row_id, product_name, review_body, clean_text,
            review_rating, sentiment_label, raw_char_len, char_len, text_group_id,
            has_rating_conflict, has_sentiment_conflict, is_empty_after_preprocessing
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            (
                str(row.review_id),
                int(row.source_row_id),
                str(row.product_name),
                str(row.review_body),
                str(row.clean_text),
                int(row.review_rating),
                str(row.sentiment_label),
                int(row.raw_char_len),
                int(row.char_len),
                str(row.text_group_id),
                int(row.has_rating_conflict),
                int(row.has_sentiment_conflict),
                int(row.is_empty_after_preprocessing),
            )
            for row in silver.itertuples(index=False)
        ),
    )
    connection.commit()


def _run_analysis_queries(connection: sqlite3.Connection, query_text: str) -> dict[str, Any]:
    statements = [statement.strip() for statement in query_text.split(";") if statement.strip()]
    results = [connection.execute(statement).fetchall() for statement in statements]
    if len(results) != 7:
        raise ETLError("analysis_queries.sql içindeki sorgu sayısı beklenenden farklı.")

    rating_distribution = [
        {"rating": int(row[0]), "count": int(row[1]), "percentage": float(row[2])}
        for row in results[0]
    ]
    sentiment_distribution = {
        str(row[0]): {"count": int(row[1]), "percentage": float(row[2])}
        for row in results[1]
    }
    product_rows = results[2]
    product_reviews = [int(row[1]) for row in product_rows]
    average_lengths = {
        str(row[0]): {
            "review_count": int(row[1]),
            "average_raw_char_len": float(row[2]),
            "average_clean_char_len": float(row[3]),
        }
        for row in results[3]
    }
    conflict_row = results[4][0]
    accounting_row = results[5][0]
    gold_row = results[6][0]
    return {
        "rating_distribution": rating_distribution,
        "sentiment_distribution": sentiment_distribution,
        "product_statistics": {
            "unique_products": len(product_rows),
            "min_reviews_per_product": min(product_reviews) if product_reviews else 0,
            "max_reviews_per_product": max(product_reviews) if product_reviews else 0,
            "mean_reviews_per_product": round(sum(product_reviews) / len(product_reviews), 4)
            if product_reviews
            else 0.0,
        },
        "average_review_length_by_sentiment": average_lengths,
        "duplicate_conflicts": {
            key: int(value)
            for key, value in zip(
                (
                    "silver_record_count",
                    "unique_clean_text_count",
                    "rating_conflict_group_count",
                    "rating_conflict_record_count",
                    "sentiment_conflict_group_count",
                    "sentiment_conflict_record_count",
                    "conflicting_positive_records",
                    "conflicting_neutral_records",
                    "conflicting_negative_records",
                ),
                conflict_row,
                strict=True,
            )
        },
        "bronze_silver_accounting": {
            "bronze_record_count": int(accounting_row[0]),
            "silver_record_count": int(accounting_row[1]),
            "exact_duplicate_rows_removed": int(accounting_row[2]),
            "bronze_minus_silver_record_count": int(accounting_row[3]),
            "other_removed_record_count": int(accounting_row[4]),
        },
        "gold_model_ready": {
            "record_count": int(gold_row[0]),
            "unassigned_split_count": int(gold_row[1]),
        },
    }


def _validate_database(connection: sqlite3.Connection, expected: dict[str, Any]) -> dict[str, Any]:
    integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok":
        raise ETLError("SQLite integrity_check başarısız.")
    foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
    if foreign_key_errors:
        raise ETLError("SQLite foreign_key_check başarısız.")

    bronze_count = int(connection.execute("SELECT COUNT(*) FROM bronze_reviews").fetchone()[0])
    silver_count = int(connection.execute("SELECT COUNT(*) FROM silver_reviews").fetchone()[0])
    gold_count = int(connection.execute("SELECT COUNT(*) FROM gold_model_ready").fetchone()[0])
    gold_text_count = int(connection.execute("SELECT COUNT(*) FROM gold_text_model_input").fetchone()[0])
    split_count = int(
        connection.execute("SELECT COUNT(*) FROM gold_model_ready WHERE split IS NOT NULL").fetchone()[0]
    )
    if bronze_count != expected["raw_row_count"]:
        raise ETLError("Bronze kayıt sayısı ham CSV ile uyuşmuyor.")
    if silver_count != expected["final_retained_row_count"] or gold_count != silver_count or gold_text_count != silver_count:
        raise ETLError("Silver/Gold kayıt sayıları uyuşmuyor.")
    if bronze_count - silver_count != expected["exact_duplicate_rows_removed"]:
        raise ETLError("Bronze-Silver muhasebesi uyuşmuyor.")
    if split_count != 0:
        raise ETLError("G05 sırasında split ataması yapılmış; G06 sınırı aşılmış.")

    silver_classes = {label: 0 for label in CLASS_ORDER}
    silver_classes.update(
        {
            str(row[0]): int(row[1])
            for row in connection.execute(
                "SELECT sentiment_label, COUNT(*) FROM silver_reviews GROUP BY sentiment_label"
            )
        }
    )
    if silver_classes != expected["final_class_counts"]:
        raise ETLError("SQLite sınıf sayıları G04 ile uyuşmuyor.")
    source_refs = int(
        connection.execute(
            "SELECT COUNT(*) FROM silver_reviews s JOIN bronze_reviews b USING (source_row_id)"
        ).fetchone()[0]
    )
    if source_refs != silver_count:
        raise ETLError("Silver-Bronze kaynak izlenebilirliği eksik.")
    return {
        "integrity_check": integrity,
        "foreign_key_errors": 0,
        "bronze_record_count": bronze_count,
        "silver_record_count": silver_count,
        "gold_model_ready_record_count": gold_count,
        "gold_text_model_input_record_count": gold_text_count,
        "split_assignments": split_count,
        "valid_bronze_references": source_refs,
        "class_counts": silver_classes,
    }


def _write_summary(path: Path, root: Path, summary: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ETLError("ETL raporu sembolik bağlantı olamaz.")
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise ETLError("Mevcut etl_summary.json başka bir dosya; üzerine yazılmadı.") from None
        if existing.get("pipeline") != PIPELINE_NAME or existing.get("schema_version") != SCHEMA_VERSION:
            raise ETLError("Mevcut rapor başka bir ETL çıktısı; üzerine yazılmadı.")

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".g05-", suffix=".json", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_etl(*, project_root: Path | None = None) -> dict[str, Any]:
    """G02/G04 doğrulanmış kaynaklardan atomik Bronze/Silver/Gold SQLite üretir."""
    root = (project_root or config.PROJECT_ROOT).resolve()
    raw_path = _resolve_inside(root / "data" / "raw" / DATASET_FILENAME, root)
    silver_path = _resolve_inside(root / "data" / "processed" / "reviews_cleaned.csv", root)
    g02_path = _resolve_inside(root / "reports" / "metrics" / "dataset_verification.json", root)
    g04_path = _resolve_inside(root / "reports" / "metrics" / "preprocessing_summary.json", root)
    schema_path = _resolve_inside(root / "sql" / "schema.sql", root)
    queries_path = _resolve_inside(root / "sql" / "analysis_queries.sql", root)
    database_dir = _resolve_inside(root / "data" / "database", root)
    database_path = database_dir / DATABASE_FILENAME
    summary_path = _resolve_inside(root / "reports" / "metrics" / SUMMARY_FILENAME, root)
    database_dir.mkdir(parents=True, exist_ok=True)

    _validate_existing_database(database_path)
    _validate_summary_target(summary_path)
    g02 = _read_json(g02_path, "G02")
    g04 = _read_json(g04_path, "G04")
    if g02.get("validation", {}).get("status") != "passed":
        raise ETLError("G02 doğrulama raporu başarılı değil.")
    if g04.get("raw_dataset_modified") is not False:
        raise ETLError("G04 raporu ham verinin değişmediğini doğrulamıyor.")

    raw_hash_before = _file_sha256(raw_path)
    if raw_hash_before != g02.get("dataset_file", {}).get("sha256"):
        raise ETLError("Ham CSV SHA-256 değeri G02 raporuyla uyuşmuyor.")
    processed_hash_before = _file_sha256(silver_path)
    raw_frame = _read_source_frame(raw_path, ("product_name", "review_rating", "review_body"))
    silver_frame = _read_source_frame(silver_path, SILVER_COLUMNS)
    raw, silver = _validate_inputs(raw_frame, silver_frame, g02, g04)

    schema_text = schema_path.read_text(encoding="utf-8")
    query_text = queries_path.read_text(encoding="utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".sentimenttr-g05-", suffix=".sqlite", dir=database_dir
    )
    os.close(descriptor)
    temporary_database = Path(temporary_name)
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(temporary_database)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = DELETE")
        connection.execute("PRAGMA synchronous = FULL")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            raise ETLError("SQLite foreign key enforcement etkinleştirilemedi.")
        connection.executescript(schema_text)
        connection.execute("BEGIN IMMEDIATE")
        metadata = {
            "project_identity": "SentimentTR",
            "pipeline": PIPELINE_NAME,
            "schema_version": str(SCHEMA_VERSION),
            "source_dataset_filename": DATASET_FILENAME,
            "source_sha256": raw_hash_before,
            "processed_dataset_sha256": processed_hash_before,
            "bronze_record_count": str(len(raw)),
            "silver_record_count": str(len(silver)),
            "exact_duplicate_rows_removed": str(g04["exact_duplicate_rows_removed"]),
        }
        connection.executemany(
            "INSERT INTO etl_metadata (key, value) VALUES (?, ?)", metadata.items()
        )
        _bulk_insert(connection, raw, silver)
        connection.commit()

        validation = _validate_database(connection, g04)
        sql_results = _run_analysis_queries(connection, query_text)
        if sql_results["bronze_silver_accounting"]["other_removed_record_count"] != 0:
            raise ETLError("Bronze/Silver muhasebesinde açıklanmamış kayıt kaybı var.")
        if _file_sha256(raw_path) != raw_hash_before or _file_sha256(silver_path) != processed_hash_before:
            raise ETLError("G05 sırasında G02/G04 kaynak dosyası değişti.")
        connection.close()
        connection = None

        summary = {
            "pipeline": PIPELINE_NAME,
            "schema_version": SCHEMA_VERSION,
            "database_filename": DATABASE_FILENAME,
            "database_size_bytes": temporary_database.stat().st_size,
            "source": {
                "raw_filename": raw_path.name,
                "raw_sha256": raw_hash_before,
                "processed_filename": silver_path.name,
                "processed_sha256": processed_hash_before,
            },
            "bronze_silver_gold": validation,
            "sql_analytics": sql_results,
            "exact_duplicate_rows_removed": int(g04["exact_duplicate_rows_removed"]),
            "gold_model_input_field": "clean_text",
            "gold_prediction_target": "sentiment_label",
            "predictive_metadata_fields": [
                "review_id",
                "source_row_id",
                "product_name",
                "review_rating",
                "split",
                "text_group_id",
                "has_rating_conflict",
                "has_sentiment_conflict",
            ],
            "models_or_splits_created": False,
        }
        if database_path.exists() and database_path.is_symlink():
            raise ETLError("Hedef veritabanı sembolik bağlantıya dönüştü; yer değiştirme iptal edildi.")
        os.replace(temporary_database, database_path)
        summary["database_size_bytes"] = database_path.stat().st_size
        _write_summary(summary_path, root, summary)
        return summary
    except Exception:
        if connection is not None:
            connection.rollback()
            connection.close()
        raise
    finally:
        temporary_database.unlink(missing_ok=True)
        Path(str(temporary_database) + "-journal").unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentimentTR Bronze/Silver/Gold ETL ve SQLite üretimi.")
    parser.parse_args(argv)
    started = time.perf_counter()
    try:
        summary = run_etl()
    except (ETLError, sqlite3.Error, OSError) as error:
        print(f"G05 ETL başarısız: {error}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    print(
        "G05 tamamlandı: "
        f"Bronze {summary['bronze_silver_gold']['bronze_record_count']:,}, "
        f"Silver/Gold {summary['bronze_silver_gold']['silver_record_count']:,}; "
        f"SQLite {summary['database_size_bytes']:,} bayt, {elapsed:.2f} sn."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
