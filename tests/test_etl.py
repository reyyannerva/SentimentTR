import hashlib
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from sentimenttr.etl import ETLError, run_etl


def _project(base: Path) -> tuple[Path, Path, Path, Path]:
    root = base / "project"
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    database_dir = root / "data" / "database"
    metrics_dir = root / "reports" / "metrics"
    sql_dir = root / "sql"
    for directory in (raw_dir, processed_dir, database_dir, metrics_dir, sql_dir):
        directory.mkdir(parents=True, exist_ok=True)
    source_sql = Path(__file__).resolve().parents[1] / "sql"
    shutil.copyfile(source_sql / "schema.sql", sql_dir / "schema.sql")
    shutil.copyfile(source_sql / "analysis_queries.sql", sql_dir / "analysis_queries.sql")
    return root, raw_dir, processed_dir, database_dir, metrics_dir


def _write_inputs(root, raw_dir, processed_dir, metrics_dir):
    raw_rows = pd.DataFrame(
        [
            ("P1", "4", "Güzel ürün"),
            ("P1", "4", "Güzel ürün"),
            ("P2", "3", "GÜZEL ÜRÜN"),
        ],
        columns=["product_name", "review_rating", "review_body"],
    )
    raw_path = raw_dir / "trendyol.csv"
    raw_rows.to_csv(raw_path, index=False, encoding="utf-8", lineterminator="\n")
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    clean_text = "güzel ürün"
    group_id = "tg_" + hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    processed_rows = pd.DataFrame(
        [
            {
                "review_id": "r000001",
                "source_row_id": 1,
                "product_name": "P1",
                "review_body": "Güzel ürün",
                "clean_text": clean_text,
                "review_rating": 4,
                "sentiment_label": "Olumlu",
                "raw_char_len": 10,
                "char_len": len(clean_text),
                "text_group_id": group_id,
                "has_rating_conflict": True,
                "has_sentiment_conflict": True,
                "is_empty_after_preprocessing": False,
            },
            {
                "review_id": "r000003",
                "source_row_id": 3,
                "product_name": "P2",
                "review_body": "GÜZEL ÜRÜN",
                "clean_text": clean_text,
                "review_rating": 3,
                "sentiment_label": "Nötr",
                "raw_char_len": 10,
                "char_len": len(clean_text),
                "text_group_id": group_id,
                "has_rating_conflict": True,
                "has_sentiment_conflict": True,
                "is_empty_after_preprocessing": False,
            },
        ]
    )
    processed_rows.to_csv(
        processed_dir / "reviews_cleaned.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    (metrics_dir / "dataset_verification.json").write_text(
        json.dumps(
            {
                "validation": {"status": "passed"},
                "dataset_file": {"sha256": raw_hash, "row_count": 3},
            }
        ),
        encoding="utf-8",
    )
    (metrics_dir / "preprocessing_summary.json").write_text(
        json.dumps(
            {
                "raw_dataset_modified": False,
                "raw_row_count": 3,
                "exact_duplicate_rows_removed": 1,
                "other_rows_removed": 0,
                "final_retained_row_count": 2,
                "final_class_counts": {"Olumsuz": 0, "Nötr": 1, "Olumlu": 1},
            }
        ),
        encoding="utf-8",
    )
    return raw_path, processed_dir / "reviews_cleaned.csv", raw_hash


def _fixture(base):
    root, raw_dir, processed_dir, database_dir, metrics_dir = _project(base)
    raw_path, processed_path, raw_hash = _write_inputs(root, raw_dir, processed_dir, metrics_dir)
    return root, raw_path, processed_path, database_dir / "reviews.db", metrics_dir, raw_hash


def test_warehouse_accounting_constraints_views_and_source_traceability(tmp_path):
    root, raw_path, processed_path, database_path, metrics_dir, raw_hash = _fixture(tmp_path)

    summary = run_etl(project_root=root)

    assert summary["bronze_silver_gold"]["bronze_record_count"] == 3
    assert summary["bronze_silver_gold"]["silver_record_count"] == 2
    assert summary["bronze_silver_gold"]["gold_model_ready_record_count"] == 2
    assert summary["bronze_silver_gold"]["valid_bronze_references"] == 2
    assert summary["bronze_silver_gold"]["class_counts"] == {"Olumsuz": 0, "Nötr": 1, "Olumlu": 1}
    assert summary["sql_analytics"]["bronze_silver_accounting"]["exact_duplicate_rows_removed"] == 1
    assert summary["sql_analytics"]["duplicate_conflicts"]["sentiment_conflict_group_count"] == 1
    assert summary["sql_analytics"]["gold_model_ready"]["unassigned_split_count"] == 2
    assert summary["database_size_bytes"] == database_path.stat().st_size
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == raw_hash
    assert processed_path.is_file()

    connection = sqlite3.connect(database_path)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT COUNT(*) FROM bronze_reviews").fetchone()[0] == 3
        assert connection.execute("SELECT COUNT(*) FROM silver_reviews").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM gold_text_model_input").fetchone()[0] == 2
        assert connection.execute(
            "SELECT COUNT(DISTINCT text_group_id) FROM silver_reviews"
        ).fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO bronze_reviews VALUES (?, ?, ?, ?)",
                (4, "P4", "geçersiz puan", 6),
            )
        connection.rollback()
    finally:
        connection.close()

    report_text = (metrics_dir / "etl_summary.json").read_text(encoding="utf-8")
    assert "Güzel ürün" not in report_text
    assert "P1" not in report_text


def test_repeated_etl_is_idempotent_and_does_not_append(tmp_path):
    root, _, _, database_path, _, _ = _fixture(tmp_path)

    first = run_etl(project_root=root)
    first_rows = (first["bronze_silver_gold"]["bronze_record_count"], first["bronze_silver_gold"]["silver_record_count"])
    second = run_etl(project_root=root)

    assert (second["bronze_silver_gold"]["bronze_record_count"], second["bronze_silver_gold"]["silver_record_count"]) == first_rows
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bronze_reviews").fetchone()[0] == 3
        assert connection.execute("SELECT COUNT(*) FROM silver_reviews").fetchone()[0] == 2


def test_unrelated_existing_database_is_not_overwritten(tmp_path):
    root, _, _, database_path, _, _ = _fixture(tmp_path)
    unrelated_bytes = b"not a SentimentTR database"
    database_path.write_bytes(unrelated_bytes)

    with pytest.raises(ETLError, match="üzerine yazılmadı"):
        run_etl(project_root=root)

    assert database_path.read_bytes() == unrelated_bytes


def test_processed_database_and_sqlite_sidecars_are_ignored_by_git():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "data/processed/reviews_cleaned.csv",
        "data/database/reviews.db",
        "data/database/reviews.db-journal",
        "data/database/reviews.db-wal",
        "data/database/reviews.db-shm",
    ):
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", relative],
            cwd=root,
        )
        assert result.returncode == 0, f"{relative} Git dışında kalmalı"
