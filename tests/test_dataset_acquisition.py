import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from sentimenttr import config
from sentimenttr.dataset import (
    DATASET_FILENAME,
    DatasetAcquisitionError,
    acquire_dataset,
    inspect_csv,
    sentiment_for_rating,
)


VALID_CSV = (
    "product_name,review_rating,review_body\n"
    "Ürün,5,Şık ve güzel\n"
)


def _project_tree(base: Path) -> tuple[Path, Path, Path]:
    project = base / "project"
    raw_dir = project / "data" / "raw"
    report_path = project / "reports" / "metrics" / "dataset_verification.json"
    raw_dir.mkdir(parents=True)
    report_path.parent.mkdir(parents=True)
    return project, raw_dir, report_path


def _make_archive(path: Path, csv_text: str = VALID_CSV, extra_members=()) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(DATASET_FILENAME, csv_text.encode("utf-8"))
        for name, content in extra_members:
            archive.writestr(name, content)
    return path


def _acquire(archive: Path, project: Path, raw_dir: Path, report_path: Path):
    return acquire_dataset(
        archive,
        project_root=project,
        raw_dir=raw_dir,
        report_path=report_path,
    )


def test_valid_archive_is_acquired_without_changing_source(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "source.zip")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    report = _acquire(source, project, raw_dir, report_path)

    copied_archive = raw_dir / "trendyol.csv.zip"
    extracted_csv = raw_dir / DATASET_FILENAME
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    assert hashlib.sha256(copied_archive.read_bytes()).hexdigest() == source_hash
    assert extracted_csv.read_bytes().endswith("Ürün,5,Şık ve güzel\n".encode("utf-8"))
    assert report["acquisition"]["original_and_copy_sha256_match"] is True
    assert report["acquisition"]["original_archive_unchanged_during_acquisition"] is True
    assert report["dataset_file"]["file_matches_archive_member"] is True
    assert report["dataset_file"]["row_count"] == 1
    historical = report["historical_proposal_comparison"]
    assert historical["historical_978_reproduced"] is False
    assert "0 farklı puan çakışmalı metin grubu" in historical["historical_978_explanation"]
    assert report_path.is_file()
    assert "Şık ve güzel" not in report_path.read_text(encoding="utf-8")
    assert str(source) not in report_path.read_text(encoding="utf-8")


def test_acquisition_is_idempotent_and_does_not_overwrite_data(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "source.zip")
    _acquire(source, project, raw_dir, report_path)
    archive_path = raw_dir / "trendyol.csv.zip"
    csv_path = raw_dir / DATASET_FILENAME
    original_state = (archive_path.read_bytes(), csv_path.read_bytes())
    original_times = (archive_path.stat().st_mtime_ns, csv_path.stat().st_mtime_ns)

    second_report = _acquire(source, project, raw_dir, report_path)

    assert (archive_path.read_bytes(), csv_path.read_bytes()) == original_state
    assert (archive_path.stat().st_mtime_ns, csv_path.stat().st_mtime_ns) == original_times
    assert second_report["validation"]["status"] == "passed"
    assert {path.name for path in raw_dir.iterdir()} == {"trendyol.csv.zip", DATASET_FILENAME}


def test_corrupted_archive_is_rejected_without_copy(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = tmp_path / "broken.zip"
    with zipfile.ZipFile(source, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(DATASET_FILENAME, VALID_CSV.encode("utf-8"))
    archive_bytes = bytearray(source.read_bytes())
    payload_offset = archive_bytes.find(VALID_CSV.encode("utf-8"))
    assert payload_offset >= 0
    archive_bytes[payload_offset] ^= 0x01
    source.write_bytes(archive_bytes)

    with pytest.raises(DatasetAcquisitionError, match="CRC"):
        _acquire(source, project, raw_dir, report_path)

    assert not (raw_dir / "trendyol.csv.zip").exists()
    assert not (raw_dir / DATASET_FILENAME).exists()


@pytest.mark.parametrize(
    "unsafe_name",
    ["../escape.txt", "/absolute.txt", "C:/outside.txt", "//server/share.txt"],
)
def test_unsafe_archive_path_is_rejected(tmp_path, unsafe_name):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "unsafe.zip", extra_members=[(unsafe_name, b"x")])

    with pytest.raises(DatasetAcquisitionError, match="yol"):
        _acquire(source, project, raw_dir, report_path)

    assert not (raw_dir / "trendyol.csv.zip").exists()


@pytest.mark.parametrize("name", ["payload.exe", "folder/script.ps1", "native.so", "runner.jar"])
def test_unexpected_executable_member_is_rejected(tmp_path, name):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "executable.zip", extra_members=[(name, b"synthetic")])

    with pytest.raises(DatasetAcquisitionError, match="çalıştırılabilir"):
        _acquire(source, project, raw_dir, report_path)


def test_unexpected_non_executable_member_is_not_extracted(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "extra.zip", extra_members=[("README.txt", b"metadata")])

    report = _acquire(source, project, raw_dir, report_path)

    assert report["validation"]["status"] == "passed"
    assert {path.name for path in raw_dir.iterdir()} == {"trendyol.csv.zip", DATASET_FILENAME}


def test_existing_different_dataset_is_never_overwritten(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "source.zip")
    existing_csv = raw_dir / DATASET_FILENAME
    existing_csv.write_text("existing content", encoding="utf-8")

    with pytest.raises(DatasetAcquisitionError):
        _acquire(source, project, raw_dir, report_path)

    assert existing_csv.read_text(encoding="utf-8") == "existing content"
    assert not (raw_dir / "trendyol.csv.zip").exists()


def test_schema_requires_all_expected_columns(tmp_path):
    csv_path = tmp_path / DATASET_FILENAME
    csv_path.write_text("product_name,review_rating\nÜrün,5\n", encoding="utf-8")

    with pytest.raises(DatasetAcquisitionError, match="zorunlu sütunları"):
        inspect_csv(csv_path)


def test_unexpected_columns_are_reported_without_dropping_data(tmp_path):
    csv_path = tmp_path / DATASET_FILENAME
    csv_path.write_text(
        "product_name,review_rating,review_body,extra\nÜrün,5,metin,x\n",
        encoding="utf-8",
    )

    report = inspect_csv(csv_path)

    assert report["unexpected_columns"] == ["extra"]
    assert report["validation"]["status"] == "failed"
    assert report["row_count"] == 1


def test_invalid_ratings_are_reported_without_repair(tmp_path):
    csv_path = tmp_path / DATASET_FILENAME
    csv_path.write_text(
        "product_name,review_rating,review_body\n"
        "Ürün,6,metin a\nÜrün,4.5,metin b\nÜrün,5.0,metin c\n"
        "Ürün,yanlış,metin d\nÜrün,,metin e\n",
        encoding="utf-8",
    )

    report = inspect_csv(csv_path)

    assert report["invalid_rating_count"] == 5
    assert report["rating_out_of_range_count"] == 1
    assert report["validation"]["status"] == "failed"
    assert csv_path.read_text(encoding="utf-8").count("5.0") == 1


def test_malformed_record_is_not_silently_skipped(tmp_path):
    csv_path = tmp_path / DATASET_FILENAME
    csv_path.write_text(
        "product_name,review_rating,review_body\nÜrün,5,metin,ek alan\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetAcquisitionError, match="sütun sayısı"):
        inspect_csv(csv_path)


def test_sentiment_mapping_uses_approved_three_classes():
    assert [sentiment_for_rating(value) for value in (1, 2, 3, 4, 5)] == [
        "Olumsuz",
        "Olumsuz",
        "Nötr",
        "Olumlu",
        "Olumlu",
    ]
    with pytest.raises(ValueError):
        sentiment_for_rating(0)


def test_duplicate_and_conflict_definitions_are_distinct(tmp_path):
    csv_path = tmp_path / DATASET_FILENAME
    csv_path.write_text(
        "product_name,review_rating,review_body\n"
        "P,5,aynı metin\nP,5,aynı metin\nP,4,aynı metin\nP,1,aynı metin\n"
        "P,4,benzer metin\nP,5,benzer metin\n",
        encoding="utf-8",
    )

    report = inspect_csv(csv_path)
    duplicates = report["duplicates"]

    assert duplicates["exact_duplicate_rows_beyond_first"] == 1
    assert duplicates["rows_in_exact_duplicate_groups"] == 2
    assert duplicates["exact_duplicate_groups"] == 1
    assert duplicates["unique_raw_texts_with_multiple_ratings"] == 2
    assert duplicates["rows_in_multiple_rating_text_groups"] == 6
    assert duplicates["unique_raw_texts_with_multiple_sentiments"] == 1
    assert duplicates["rows_in_multiple_sentiment_text_groups"] == 4


def test_outputs_cannot_be_redirected_outside_project_data_dirs(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "source.zip")
    outside = tmp_path / "outside"

    with pytest.raises(DatasetAcquisitionError, match="hedefi"):
        acquire_dataset(
            source,
            project_root=project,
            raw_dir=outside,
            report_path=report_path,
        )

    assert not outside.exists()


def test_report_target_cannot_be_redirected_outside_project(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "source.zip")
    outside_report = tmp_path / "outside.json"

    with pytest.raises(DatasetAcquisitionError, match="Rapor hedefi"):
        acquire_dataset(
            source,
            project_root=project,
            raw_dir=raw_dir,
            report_path=outside_report,
        )

    assert not outside_report.exists()
    assert not (raw_dir / "trendyol.csv.zip").exists()


def test_unrelated_report_is_never_overwritten(tmp_path):
    project, raw_dir, report_path = _project_tree(tmp_path)
    source = _make_archive(tmp_path / "source.zip")
    existing_report = '{"private": "keep this"}\n'
    report_path.write_text(existing_report, encoding="utf-8")

    with pytest.raises(DatasetAcquisitionError, match="tanınmıyor"):
        _acquire(source, project, raw_dir, report_path)

    assert report_path.read_text(encoding="utf-8") == existing_report
    assert not (raw_dir / "trendyol.csv.zip").exists()


def test_raw_archives_and_csv_are_ignored_by_git():
    for relative_path in ("data/raw/trendyol.csv", "data/raw/trendyol.csv.zip"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", relative_path],
            cwd=config.PROJECT_ROOT,
        )
        assert result.returncode == 0, f"{relative_path} Git dışında kalmalı"
