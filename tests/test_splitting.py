import hashlib
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from sentimenttr.dataset import SENTIMENT_LABELS
from sentimenttr.splitting import (
    SplitError,
    _fingerprint,
    build_group_assignments,
    require_complete_splits,
    run_splitting,
)


LABEL_RATINGS = {"Olumlu": 4, "Nötr": 3, "Olumsuz": 2}


def _synthetic_frame():
    rows = []
    source_row_id = 1
    for label in ("Olumlu", "Nötr", "Olumsuz"):
        for index in range(30):
            text = f"{label.lower()} bağımsız yorum {index}"
            rows.append(
                {
                    "review_id": f"r{source_row_id:06d}",
                    "source_row_id": source_row_id,
                    "product_name": f"P{index % 7}",
                    "clean_text": text,
                    "review_rating": LABEL_RATINGS[label],
                    "sentiment_label": label,
                    "text_group_id": "tg_" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "has_rating_conflict": False,
                    "has_sentiment_conflict": False,
                    "split": None,
                }
            )
            source_row_id += 1

    for index in range(12):
        text = f"karışık etiketli grup {index}"
        group_id = "tg_" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        for label in ("Olumlu", "Nötr", "Olumsuz"):
            rows.append(
                {
                    "review_id": f"r{source_row_id:06d}",
                    "source_row_id": source_row_id,
                    "product_name": f"P{index % 5}",
                    "clean_text": text,
                    "review_rating": LABEL_RATINGS[label],
                    "sentiment_label": label,
                    "text_group_id": group_id,
                    "has_rating_conflict": True,
                    "has_sentiment_conflict": True,
                    "split": None,
                }
            )
            source_row_id += 1
    return pd.DataFrame(rows)


def _write_project(tmp_path: Path):
    root = tmp_path / "project"
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    database_dir = root / "data" / "database"
    metrics_dir = root / "reports" / "metrics"
    sql_dir = root / "sql"
    for directory in (raw_dir, processed_dir, database_dir, metrics_dir, sql_dir):
        directory.mkdir(parents=True, exist_ok=True)
    project_sql = Path(__file__).resolve().parents[1] / "sql"
    shutil.copyfile(project_sql / "schema.sql", sql_dir / "schema.sql")
    shutil.copyfile(project_sql / "analysis_queries.sql", sql_dir / "analysis_queries.sql")

    frame = _synthetic_frame()
    raw_frame = frame[["product_name", "review_rating", "clean_text"]].rename(
        columns={"clean_text": "review_body"}
    )
    raw_path = raw_dir / "trendyol.csv"
    raw_frame.to_csv(raw_path, index=False, encoding="utf-8", lineterminator="\n")
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    processed = raw_frame.copy()
    processed.insert(0, "source_row_id", frame["source_row_id"].to_numpy())
    processed.insert(0, "review_id", frame["review_id"].to_numpy())
    processed["clean_text"] = frame["clean_text"].to_numpy()
    processed["sentiment_label"] = frame["sentiment_label"].to_numpy()
    processed["raw_char_len"] = processed["review_body"].str.len()
    processed["char_len"] = frame["clean_text"].str.len().to_numpy()
    processed["text_group_id"] = frame["text_group_id"].to_numpy()
    processed["has_rating_conflict"] = frame["has_rating_conflict"].to_numpy()
    processed["has_sentiment_conflict"] = frame["has_sentiment_conflict"].to_numpy()
    processed["is_empty_after_preprocessing"] = False
    processed_path = processed_dir / "reviews_cleaned.csv"
    processed.to_csv(processed_path, index=False, encoding="utf-8", lineterminator="\n")
    processed_hash = hashlib.sha256(processed_path.read_bytes()).hexdigest()

    g02 = {
        "validation": {"status": "passed"},
        "dataset_file": {"sha256": raw_hash, "row_count": len(raw_frame)},
    }
    g04 = {
        "raw_dataset_modified": False,
        "source": {"sha256": raw_hash},
        "raw_row_count": len(raw_frame),
        "final_retained_row_count": len(processed),
        "exact_duplicate_rows_removed": 0,
        "other_rows_removed": 0,
        "final_class_counts": {label: int(frame["sentiment_label"].eq(label).sum()) for label in LABEL_RATINGS},
    }
    g05 = {
        "source": {"raw_sha256": raw_hash, "processed_sha256": processed_hash},
        "bronze_silver_gold": {
            "bronze_record_count": len(raw_frame),
            "silver_record_count": len(processed),
            "gold_model_ready_record_count": len(processed),
            "class_counts": g04["final_class_counts"],
        },
    }
    (metrics_dir / "dataset_verification.json").write_text(json.dumps(g02), encoding="utf-8")
    (metrics_dir / "preprocessing_summary.json").write_text(json.dumps(g04), encoding="utf-8")
    (metrics_dir / "etl_summary.json").write_text(json.dumps(g05), encoding="utf-8")

    database_path = database_dir / "reviews.db"
    # Model the G05 v1 database: no Silver split column and Gold exposes NULL.
    schema = (sql_dir / "schema.sql").read_text(encoding="utf-8")
    schema = schema.replace("PRAGMA user_version = 2;", "PRAGMA user_version = 1;")
    schema = schema.replace(
        "    split TEXT CHECK (split IS NULL OR split IN ('train', 'validation', 'test')),\n", ""
    )
    schema = schema.replace("CREATE INDEX idx_silver_split ON silver_reviews(split);\n", "")
    schema = schema.replace("    split,\n", "    NULL AS split,\n")
    with sqlite3.connect(database_path) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(schema)
        connection.execute("BEGIN")
        connection.execute(
            "INSERT INTO etl_metadata(key,value) VALUES('project_identity','SentimentTR')"
        )
        connection.execute("INSERT INTO etl_metadata(key,value) VALUES('schema_version','1')")
        connection.execute("INSERT INTO etl_metadata(key,value) VALUES('source_sha256',?)", (raw_hash,))
        connection.execute("INSERT INTO etl_metadata(key,value) VALUES('processed_dataset_sha256',?)", (processed_hash,))
        connection.execute("INSERT INTO etl_metadata(key,value) VALUES('exact_duplicate_rows_removed','0')")
        connection.executemany(
            "INSERT INTO bronze_reviews(source_row_id,product_name,review_body,review_rating) VALUES(?,?,?,?)",
            [
                (int(row.source_row_id), str(row.product_name), str(row.review_body), int(row.review_rating))
                for row in processed.itertuples(index=False)
            ],
        )
        connection.executemany(
            """INSERT INTO silver_reviews(
                review_id,source_row_id,product_name,review_body,clean_text,review_rating,
                sentiment_label,raw_char_len,char_len,text_group_id,has_rating_conflict,
                has_sentiment_conflict,is_empty_after_preprocessing
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    str(row.review_id), int(row.source_row_id), str(row.product_name),
                    str(row.review_body), str(row.clean_text), int(row.review_rating),
                    str(row.sentiment_label), int(row.raw_char_len), int(row.char_len),
                    str(row.text_group_id), int(row.has_rating_conflict),
                    int(row.has_sentiment_conflict), int(row.is_empty_after_preprocessing),
                )
                for row in processed.itertuples(index=False)
            ],
        )
        connection.commit()
    return root, frame, database_path


def test_group_split_is_deterministic_leakage_safe_and_stratified():
    frame = _synthetic_frame()
    first, first_details = build_group_assignments(frame, seed=42, allocation_candidates=64)
    shuffled = frame.sample(frac=1, random_state=8).reset_index(drop=True)
    second, second_details = build_group_assignments(shuffled, seed=42, allocation_candidates=64)

    left = first[["review_id", "split"]].sort_values("review_id").reset_index(drop=True)
    right = second[["review_id", "split"]].sort_values("review_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    assert first_details["random_seed"] == 42
    assert first["split"].notna().all()
    assert first.groupby("text_group_id")["split"].nunique().max() == 1
    assert first.groupby("clean_text")["split"].nunique().max() == 1
    for partition in ("train", "validation", "test"):
        subset = first.loc[first["split"].eq(partition)]
        assert set(subset["sentiment_label"]) == set(LABEL_RATINGS)
    mixed_groups = first.loc[first["has_sentiment_conflict"], "text_group_id"].unique()
    assert first.loc[first["text_group_id"].isin(mixed_groups)].groupby("text_group_id")["split"].nunique().max() == 1


def test_fingerprint_is_independent_of_row_order():
    frame = _synthetic_frame()
    first = frame.assign(split="train")
    second = first.sample(frac=1, random_state=29)

    assert _fingerprint(first, ["review_id", "source_row_id", "text_group_id", "split"])
    assert _fingerprint(first, ["review_id", "source_row_id", "text_group_id", "split"]) == _fingerprint(
        second, ["review_id", "source_row_id", "text_group_id", "split"]
    )


def test_sqlite_migration_split_persistence_guard_and_idempotency(tmp_path):
    root, frame, database_path = _write_project(tmp_path)
    with sqlite3.connect(database_path) as connection:
        with pytest.raises(SplitError, match="bütün Gold kayıtlarının"):
            require_complete_splits(connection)

    first = run_splitting(project_root=root, allocation_candidates=64)
    assert first["database_validation"]["schema_version"] == 2
    assert first["database_validation"]["complete_gold_assignments"] == len(frame)
    assert first["leakage_checks"]["no_text_group_id_overlap"] is True
    assert first["partitions"]["test"]["sentiment_conflict_group_count"] > 0
    with sqlite3.connect(database_path) as connection:
        assert require_complete_splits(connection) == len(frame)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT split FROM gold_model_ready WHERE split IS NULL").fetchall() == []

    second = run_splitting(project_root=root, allocation_candidates=64)
    assert second["assignment_fingerprint"] == first["assignment_fingerprint"]
    manifest_path = root / "data/processed/split_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    assert len(manifest) == len(frame)
    assert manifest["text_group_id"].nunique() == frame["text_group_id"].nunique()
    summary_text = (root / "reports/metrics/split_summary.json").read_text(encoding="utf-8")
    assert not any(text in summary_text for text in frame["clean_text"].head(5))


def test_assignment_guard_rejects_invalid_partition_values(tmp_path):
    database = tmp_path / "small.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE silver_reviews(split TEXT)")
        connection.execute("CREATE VIEW gold_model_ready AS SELECT split FROM silver_reviews")
        connection.executemany("INSERT INTO silver_reviews VALUES (?)", [("train",), ("other",)])
        with pytest.raises(SplitError, match="geçerli split"):
            require_complete_splits(connection)
