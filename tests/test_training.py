import hashlib
import json
import sqlite3

import pandas as pd
import pytest

from sentimenttr import training
from sentimenttr.splitting import _fingerprint
from sentimenttr.training import (
    TrainingDataError,
    load_development_data,
    load_experiment,
    predict_texts,
    run_experiments,
    verify_frozen_split,
)

PHRASES = {
    "Olumlu": ["harika ürün çok güzel", "çok beğendim teşekkürler", "mükemmel kalite hızlı kargo"],
    "Nötr": ["idare eder fena değil", "fiyatına göre orta", "normal bir ürün işte"],
    "Olumsuz": ["berbat ürün iade ettim", "hiç beğenmedim kötü", "bozuk geldi rezalet"],
}
TEST_SECRET = "gizli test metni asla okunmamalı"


def _make_db(path, *, null_split=False):
    rows = []
    index = 0
    for split, repeats in (("train", 6), ("validation", 2), ("test", 2)):
        for label, phrases in PHRASES.items():
            for r in range(repeats):
                for phrase in phrases:
                    index += 1
                    text = TEST_SECRET + f" {index}" if split == "test" else f"{phrase} {split} {r}"
                    rows.append(
                        {
                            "review_id": f"r{index:05d}",
                            "source_row_id": index,
                            "clean_text": text,
                            "sentiment_label": label,
                            "text_group_id": "tg_" + hashlib.sha256(text.encode()).hexdigest(),
                            "split": None if null_split else split,
                        }
                    )
    frame = pd.DataFrame(rows)
    with sqlite3.connect(path) as connection:
        frame.to_sql("silver_reviews", connection, index=False)
        connection.execute("CREATE TABLE etl_metadata (key TEXT PRIMARY KEY, value TEXT)")
        connection.execute(
            "CREATE VIEW gold_model_ready AS SELECT review_id, source_row_id, clean_text, "
            "sentiment_label, split, text_group_id FROM silver_reviews"
        )
        connection.execute(
            "CREATE VIEW gold_text_model_input AS SELECT review_id, clean_text, sentiment_label, "
            "split, text_group_id FROM silver_reviews"
        )
        fingerprint = _fingerprint(frame.astype({"split": str}), ["review_id", "source_row_id", "text_group_id", "split"])
        connection.execute(
            "INSERT INTO etl_metadata VALUES ('g06_assignment_fingerprint', ?)", (fingerprint,)
        )
    return fingerprint


def test_split_guard_rejects_incomplete_and_mismatched_splits(tmp_path):
    db = tmp_path / "null.db"
    _make_db(db, null_split=True)
    with sqlite3.connect(db) as connection, pytest.raises(ValueError):
        verify_frozen_split(connection, "x")

    db = tmp_path / "ok.db"
    fingerprint = _make_db(db)
    with sqlite3.connect(db) as connection:
        assert verify_frozen_split(connection, fingerprint)["assignment_fingerprint"] == fingerprint
        with pytest.raises(TrainingDataError, match="fingerprint"):
            verify_frozen_split(connection, "0" * 64)
        connection.execute("UPDATE silver_reviews SET split='validation' WHERE review_id='r00001'")
        with pytest.raises(TrainingDataError, match="fingerprint"):
            verify_frozen_split(connection, fingerprint)


def test_development_loader_never_returns_test_rows(tmp_path):
    db = tmp_path / "ok.db"
    _make_db(db)
    with sqlite3.connect(db) as connection:
        data = load_development_data(connection)
        assert set(data) == {"train", "validation"}
        combined = pd.concat(data.values())
        assert not combined["clean_text"].str.contains(TEST_SECRET).any()
        with pytest.raises(TrainingDataError):
            load_development_data(connection, ("train", "test"))


def test_pipeline_pairs_models_with_representations_and_reloads(tmp_path):
    db = tmp_path / "ok.db"
    fingerprint = _make_db(db)
    report = run_experiments(
        database_path=db,
        artifacts_dir=tmp_path / "models",
        metrics_dir=tmp_path / "metrics",
        expected_fingerprint=fingerprint,
        progress=lambda _message: None,
    )
    assert report["test_partition_accessed"] is False
    assert [r["experiment_id"] for r in report["experiments"]] == list(training.EXPERIMENTS)
    manifest = report["artifacts"]
    for experiment_id, (representation, _kind, _desc) in training.EXPERIMENTS.items():
        assert manifest["experiments"][experiment_id]["representation"] == (representation or "none")
    assert set(manifest["vectorizers"]) == {"word", "char"}
    baseline = report["experiments"][0]["validation"]
    recalls = sorted(baseline["per_class"][c]["recall"] for c in baseline["per_class"])
    assert recalls == [0.0, 0.0, 1.0]  # tek sınıf tahmin eder

    vectorizer, model = load_experiment("E04", tmp_path / "models")
    assert vectorizer.analyzer == "char"
    assert model.n_features_in_ == len(vectorizer.vocabulary_)
    assert predict_texts(["HARİKA ürün, çok güzel"], "E01", tmp_path / "models") == ["Olumlu"]

    summary = json.loads((tmp_path / "metrics" / "baseline_experiments.json").read_text(encoding="utf-8"))
    serialized = json.dumps(summary, ensure_ascii=False)
    assert TEST_SECRET not in serialized and "harika ürün" not in serialized
    assert len(pd.read_csv(tmp_path / "metrics" / "baseline_comparison.csv")) == 7
