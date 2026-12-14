"""Trendyol yorum arşivini güvenle edinir ve ham veri istatistiklerini doğrular."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from sentimenttr import config

OFFICIAL_SOURCE_URL = (
    "https://www.kaggle.com/datasets/alpsencerzdemir/"
    "trendyol-product-reviews-and-ratings-dataset"
)
PUBLISHER = "alpsencerzdemir"
SCRAPER_SOURCE_URL = "https://github.com/Alpsencer68/trendyol_comment_scraper"
DATASET_FILENAME = "trendyol.csv"
ARCHIVE_FILENAME = "trendyol.csv.zip"
REPORT_FILENAME = "dataset_verification.json"
EXPECTED_COLUMNS = ("product_name", "review_rating", "review_body")
SENTIMENT_LABELS = {1: "Olumsuz", 2: "Olumsuz", 3: "Nötr", 4: "Olumlu", 5: "Olumlu"}
EXECUTABLE_SUFFIXES = {
    ".app",
    ".bat",
    ".bin",
    ".cmd",
    ".com",
    ".cpl",
    ".dll",
    ".dylib",
    ".elf",
    ".exe",
    ".hta",
    ".jar",
    ".js",
    ".msi",
    ".ocx",
    ".py",
    ".ps1",
    ".scr",
    ".sh",
    ".so",
    ".vbs",
    ".wsf",
}
DISK_RESERVE_BYTES = 32 * 1024 * 1024
COPY_BUFFER_SIZE = 1024 * 1024


class DatasetAcquisitionError(ValueError):
    """Kullanıcı girdisi veya veri bütünlüğü nedeniyle güvenli işlem yapılamadı."""


def sentiment_for_rating(rating: int) -> str:
    """Yıldız puanını onaylı üç sınıftan birine eşler."""
    try:
        return SENTIMENT_LABELS[rating]
    except KeyError:
        raise ValueError("Puan 1 ile 5 arasında bir tamsayı olmalıdır.") from None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(COPY_BUFFER_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _resolve_output_paths(
    project_root: Path | None,
    raw_dir: Path | None,
    report_path: Path | None,
) -> tuple[Path, Path]:
    root = (project_root or config.PROJECT_ROOT).resolve()
    default_raw = config.RAW_DIR if project_root is None and raw_dir is None else root / "data" / "raw"
    default_report = (
        config.METRICS_DIR / REPORT_FILENAME
        if project_root is None and report_path is None
        else root / "reports" / "metrics" / REPORT_FILENAME
    )
    raw = (raw_dir or default_raw).resolve()
    report = (report_path or default_report).resolve()
    expected_raw = (root / "data" / "raw").resolve()
    expected_report = (root / "reports" / "metrics" / REPORT_FILENAME).resolve()

    if raw != expected_raw or not _is_within(raw, root):
        raise DatasetAcquisitionError("Ham veri hedefi proje data/raw dizini olmalıdır.")
    if report != expected_report or not _is_within(report, root):
        raise DatasetAcquisitionError("Rapor hedefi proje reports/metrics dizini olmalıdır.")
    return raw, report


def _validate_member_name(info: zipfile.ZipInfo) -> PurePosixPath:
    name = info.filename
    if not name or "\x00" in name or "\\" in name:
        raise DatasetAcquisitionError("Arşivde güvenli olmayan bir üye yolu bulundu.")

    posix_path = PurePosixPath(name)
    windows_path = PureWindowsPath(name)
    raw_parts = name.split("/")
    parts = raw_parts[:-1] if info.is_dir() and raw_parts[-1] == "" else raw_parts
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise DatasetAcquisitionError("Arşivde mutlak veya dizin dışına çıkan bir yol bulundu.")

    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise DatasetAcquisitionError("Arşivde sembolik bağlantı bulundu.")
    if not info.is_dir() and (
        PurePosixPath(name).suffix.lower() in EXECUTABLE_SUFFIXES or mode & 0o111
    ):
        raise DatasetAcquisitionError("Arşivde beklenmeyen çalıştırılabilir dosya bulundu.")
    if info.flag_bits & 0x1:
        raise DatasetAcquisitionError("Şifreli arşiv üyeleri desteklenmiyor.")
    return posix_path


def _inspect_archive(archive_path: Path) -> tuple[zipfile.ZipInfo, list[dict[str, Any]]]:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members: list[dict[str, Any]] = []
            names: set[str] = set()
            candidates: list[zipfile.ZipInfo] = []

            for info in archive.infolist():
                member_path = _validate_member_name(info)
                normalized_name = member_path.as_posix().casefold()
                if normalized_name in names:
                    raise DatasetAcquisitionError("Arşivde yinelenen üye yolu bulundu.")
                names.add(normalized_name)
                members.append(
                    {
                        "name": info.filename,
                        "compressed_size_bytes": info.compress_size,
                        "uncompressed_size_bytes": info.file_size,
                        "is_directory": info.is_dir(),
                    }
                )
                if not info.is_dir() and member_path.name.casefold() == DATASET_FILENAME:
                    candidates.append(info)

            if len(candidates) != 1:
                raise DatasetAcquisitionError(
                    "Arşivde tam olarak bir trendyol.csv dosyası bulunmalıdır."
                )
            if archive.testzip() is not None:
                raise DatasetAcquisitionError("Arşiv CRC bütünlük denetiminden geçmedi.")
            return candidates[0], members
    except zipfile.BadZipFile:
        raise DatasetAcquisitionError("Kaynak dosya geçerli bir ZIP arşivi değil.") from None
    except (OSError, NotImplementedError, RuntimeError) as error:
        raise DatasetAcquisitionError("ZIP arşivi okunamadı veya doğrulanamadı.") from error


def _copy_exclusive(source: Path, destination: Path) -> None:
    created = False
    try:
        with source.open("rb") as source_file, destination.open("xb") as destination_file:
            created = True
            shutil.copyfileobj(source_file, destination_file, COPY_BUFFER_SIZE)
            destination_file.flush()
            os.fsync(destination_file.fileno())
    except FileExistsError:
        raise DatasetAcquisitionError("Hedef dosya zaten var; üzerine yazılmadı.") from None
    except OSError as error:
        if created:
            destination.unlink(missing_ok=True)
        raise DatasetAcquisitionError("Dosya güvenli biçimde kopyalanamadı.") from error


def _detect_csv_format(path: Path) -> tuple[str, str]:
    with path.open("rb") as file:
        sample = file.read(262_144)
    if not sample:
        raise DatasetAcquisitionError("CSV dosyası boş.")

    if sample.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    else:
        try:
            sample.decode("utf-8")
            encoding = "utf-8"
        except UnicodeDecodeError:
            try:
                sample.decode("cp1254")
                encoding = "cp1254"
            except UnicodeDecodeError:
                raise DatasetAcquisitionError("CSV kodlaması desteklenmiyor.") from None

    decoded_sample = sample.decode(encoding)
    header_line = decoded_sample.splitlines()[0]
    candidates: list[tuple[int, str, list[str]]] = []
    try:
        for delimiter in (",", ";", "\t", "|"):
            fields = next(csv.reader([header_line], delimiter=delimiter, strict=True))
            candidates.append((len(fields), delimiter, fields))
    except (csv.Error, StopIteration):
        raise DatasetAcquisitionError("CSV başlığı okunamadı.") from None

    expected_hits = [
        candidate
        for candidate in candidates
        if set(EXPECTED_COLUMNS).issubset(candidate[2])
    ]
    if len(expected_hits) == 1:
        delimiter = expected_hits[0][1]
    else:
        best_score = max(candidate[0] for candidate in candidates)
        best = [candidate for candidate in candidates if candidate[0] == best_score]
        if len(best) != 1:
            raise DatasetAcquisitionError("CSV ayıracı tek anlamlı biçimde belirlenemedi.")
        delimiter = best[0][1]
    return encoding, delimiter


def _parse_rating(value: str) -> tuple[str, int | None, bool]:
    if value == "":
        return "missing", None, False
    if value.isspace():
        return "whitespace_only", None, False

    stripped = value.strip()
    if re.fullmatch(r"[+-]?\d+", stripped):
        rating = int(stripped)
        if 1 <= rating <= 5:
            return "integer", rating, False
        return "integer", None, True

    try:
        numeric_value = Decimal(stripped)
    except InvalidOperation:
        return "non_numeric", None, False
    if not numeric_value.is_finite():
        return "non_numeric", None, False
    return "non_integer_numeric", None, numeric_value < 1 or numeric_value > 5


def inspect_csv(path: Path) -> dict[str, Any]:
    """CSV şemasını ve güvenli agregatları inceler; metinleri döndürmez."""
    encoding, delimiter = _detect_csv_format(path)
    missing_values: Counter[str] = Counter()
    whitespace_values: Counter[str] = Counter()
    rating_types: Counter[str] = Counter()
    rating_counts: Counter[int] = Counter()
    row_counts: Counter[tuple[str, ...]] = Counter()
    product_names: set[str] = set()
    rating_groups: dict[str, Counter[str]] = defaultdict(Counter)
    sentiment_groups: dict[str, set[str]] = defaultdict(set)
    malformed_records = 0
    row_count = 0
    invalid_ratings = 0
    out_of_range_ratings = 0
    padded_rating_values = 0

    try:
        with path.open("r", encoding=encoding, newline="") as file:
            reader = csv.reader(file, delimiter=delimiter, strict=True)
            header = next(reader, None)
            if not header:
                raise DatasetAcquisitionError("CSV başlığı bulunamadı.")
            if len(set(header)) != len(header):
                raise DatasetAcquisitionError("CSV başlığında yinelenen sütun adı var.")

            missing_columns = [column for column in EXPECTED_COLUMNS if column not in header]
            if missing_columns:
                raise DatasetAcquisitionError(
                    "CSV zorunlu sütunları içermiyor: " + ", ".join(missing_columns)
                )
            unexpected_columns = [column for column in header if column not in EXPECTED_COLUMNS]

            for row in reader:
                if len(row) != len(header):
                    malformed_records += 1
                    continue

                record = dict(zip(header, row, strict=True))
                row_count += 1
                row_counts[tuple(row)] += 1

                for column, value in record.items():
                    if value == "":
                        missing_values[column] += 1
                    elif value.isspace():
                        whitespace_values[column] += 1

                product_name = record["product_name"]
                if product_name.strip():
                    product_names.add(product_name)

                raw_rating = record["review_rating"]
                rating_type, rating, out_of_range = _parse_rating(raw_rating)
                rating_types[rating_type] += 1
                out_of_range_ratings += int(out_of_range)
                padded_rating_values += int(raw_rating != raw_rating.strip())
                if rating is None:
                    invalid_ratings += 1
                else:
                    rating_counts[rating] += 1

                review_text = record["review_body"]
                if review_text.strip():
                    rating_groups.setdefault(review_text, Counter())
                    if rating is not None:
                        rating_groups[review_text][rating] += 1
                        sentiment_groups[review_text].add(sentiment_for_rating(rating))

    except csv.Error:
        raise DatasetAcquisitionError("CSV ayrıştırıcısı hatalı bir kayıtla karşılaştı.") from None
    except UnicodeDecodeError:
        raise DatasetAcquisitionError("CSV metni seçilen kodlamayla okunamadı.") from None
    except OSError as error:
        raise DatasetAcquisitionError("CSV dosyası okunamadı.") from error

    if malformed_records:
        raise DatasetAcquisitionError(
            f"CSV içinde sütun sayısı başlıkla uyuşmayan {malformed_records} kayıt var."
        )

    exact_duplicate_groups = [count for count in row_counts.values() if count > 1]
    conflicting_rating_groups = [
        counts for counts in rating_groups.values() if len(counts) > 1
    ]
    conflicting_sentiment_groups = [
        labels for labels in sentiment_groups.values() if len(labels) > 1
    ]
    valid_rating_count = sum(rating_counts.values())
    sentiment_counts = {
        "Olumsuz": rating_counts[1] + rating_counts[2],
        "Nötr": rating_counts[3],
        "Olumlu": rating_counts[4] + rating_counts[5],
    }
    sentiment_percentages = {
        label: round(count / valid_rating_count * 100, 2) if valid_rating_count else 0.0
        for label, count in sentiment_counts.items()
    }
    errors = []
    if unexpected_columns:
        errors.append("unexpected_columns")
    if invalid_ratings:
        errors.append("invalid_rating_values")

    return {
        "encoding": encoding,
        "delimiter": delimiter,
        "columns": header,
        "required_columns": list(EXPECTED_COLUMNS),
        "csv_parser_field_types": {column: "string" for column in header},
        "logical_column_types": {
            "product_name": "string",
            "review_rating": "integer-like text, validated as integer",
            "review_body": "string",
        },
        "unexpected_columns": unexpected_columns,
        "row_count": row_count,
        "unique_nonblank_products": len(product_names),
        "missing_values_by_column": {
            column: missing_values[column] for column in header
        },
        "whitespace_only_values_by_column": {
            column: whitespace_values[column] for column in header
        },
        "missing_values_total": sum(missing_values.values()),
        "whitespace_only_values_total": sum(whitespace_values.values()),
        "rating_value_types": {
            key: rating_types[key]
            for key in ("integer", "non_integer_numeric", "non_numeric", "missing", "whitespace_only")
        },
        "rating_out_of_range_count": out_of_range_ratings,
        "rating_whitespace_padded_count": padded_rating_values,
        "valid_rating_count": valid_rating_count,
        "invalid_rating_count": invalid_ratings,
        "rating_counts": {str(rating): rating_counts[rating] for rating in range(1, 6)},
        "sentiment_counts": sentiment_counts,
        "sentiment_percentages": sentiment_percentages,
        "duplicates": {
            "exact_duplicate_rows_beyond_first": sum(count - 1 for count in exact_duplicate_groups),
            "rows_in_exact_duplicate_groups": sum(exact_duplicate_groups),
            "exact_duplicate_groups": len(exact_duplicate_groups),
            "unique_nonblank_raw_review_texts": len(rating_groups),
            "unique_raw_texts_with_multiple_ratings": len(conflicting_rating_groups),
            "rows_in_multiple_rating_text_groups": sum(
                sum(counts.values()) for counts in conflicting_rating_groups
            ),
            "rows_beyond_first_in_multiple_rating_text_groups": sum(
                sum(counts.values()) - 1 for counts in conflicting_rating_groups
            ),
            "unique_raw_texts_with_multiple_sentiments": len(conflicting_sentiment_groups),
            "rows_in_multiple_sentiment_text_groups": sum(
                sum(rating_groups[text].values())
                for text, labels in sentiment_groups.items()
                if len(labels) > 1
            ),
        },
        "validation": {
            "status": "passed" if not errors else "failed",
            "errors": errors,
            "malformed_record_count": malformed_records,
        },
    }


def _write_member_to_temp(
    archive_path: Path,
    member_name: str,
    raw_dir: Path,
) -> tuple[Path, str, int]:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".dataset-", suffix=".tmp", dir=raw_dir
    )
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    byte_count = 0
    try:
        with os.fdopen(file_descriptor, "wb") as target, zipfile.ZipFile(archive_path) as archive:
            with archive.open(member_name) as source:
                while chunk := source.read(COPY_BUFFER_SIZE):
                    target.write(chunk)
                    digest.update(chunk)
                    byte_count += len(chunk)
            target.flush()
            os.fsync(target.fileno())
        return temporary_path, digest.hexdigest(), byte_count
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        temporary_path.unlink(missing_ok=True)
        raise DatasetAcquisitionError("CSV üyesi güvenli biçimde çıkarılamadı.") from error


def _validate_report_target(path: Path) -> None:
    if path.is_symlink():
        raise DatasetAcquisitionError("Doğrulama raporu hedefi sembolik bağlantı; üzerine yazılmadı.")
    if path.exists():
        try:
            existing_report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise DatasetAcquisitionError(
                "Mevcut rapor doğrulama raporu değil; üzerine yazılmadı."
            ) from None
        if not isinstance(existing_report, dict) or existing_report.get("report_schema_version") != 1:
            raise DatasetAcquisitionError(
                "Mevcut rapor biçimi tanınmıyor; üzerine yazılmadı."
            )


def _write_json_report(path: Path, report: dict[str, Any]) -> None:
    _validate_report_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".verification-", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        temporary_path.unlink(missing_ok=True)
        raise DatasetAcquisitionError("Toplu doğrulama raporu yazılamadı.") from error


def acquire_dataset(
    archive_path: str | Path,
    *,
    project_root: Path | None = None,
    raw_dir: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Arşivi data/raw içine alır, CSV'yi çıkarır ve agregat raporu üretir."""
    raw, report_file = _resolve_output_paths(project_root, raw_dir, report_path)
    _validate_report_target(report_file)

    try:
        source = Path(archive_path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise DatasetAcquisitionError("Kaynak arşiv bulunamadı veya çözümlenemedi.") from None
    if not source.is_file():
        raise DatasetAcquisitionError("Kaynak arşiv normal bir dosya olmalıdır.")

    source_size = source.stat().st_size
    source_hash_before = _sha256_file(source)
    source_member, source_members = _inspect_archive(source)
    source_member_digest = hashlib.sha256()
    source_member_size = 0
    with zipfile.ZipFile(source) as source_zip:
        with source_zip.open(source_member.filename) as source_csv:
            for chunk in iter(lambda: source_csv.read(COPY_BUFFER_SIZE), b""):
                source_member_digest.update(chunk)
                source_member_size += len(chunk)
    source_member_hash = source_member_digest.hexdigest()
    if source_member_size != source_member.file_size:
        raise DatasetAcquisitionError("Kaynak CSV üyesinin açılmış boyutu ZIP metaverisiyle uyuşmuyor.")

    raw.mkdir(parents=True, exist_ok=True)
    archive_copy = raw / ARCHIVE_FILENAME
    dataset_file = raw / DATASET_FILENAME
    if archive_copy.is_symlink():
        raise DatasetAcquisitionError("Arşiv hedefi sembolik bağlantı; üzerine yazılmadı.")
    if archive_copy.exists():
        if not archive_copy.is_file() or _sha256_file(archive_copy) != source_hash_before:
            raise DatasetAcquisitionError("Mevcut arşiv kopyası farklı; üzerine yazılmadı.")
        copied_member, copied_members = _inspect_archive(archive_copy)
        if copied_member.filename != source_member.filename:
            raise DatasetAcquisitionError("Arşiv kopyasının içeriği kaynakla uyuşmuyor.")
        archive_members = copied_members
    else:
        archive_members = source_members

    if dataset_file.is_symlink():
        raise DatasetAcquisitionError("CSV hedefi sembolik bağlantı; üzerine yazılmadı.")
    if dataset_file.exists() and not dataset_file.is_file():
        raise DatasetAcquisitionError("CSV hedefi normal bir dosya değil; üzerine yazılmadı.")
    if dataset_file.exists() and _sha256_file(dataset_file) != source_member_hash:
        raise DatasetAcquisitionError("Mevcut CSV arşiv üyesiyle uyuşmuyor; üzerine yazılmadı.")

    copied_size_needed = 0 if archive_copy.exists() else source_size
    extracted_size_needed = 0 if dataset_file.exists() else source_member.file_size * 2
    needed_space = copied_size_needed + extracted_size_needed + DISK_RESERVE_BYTES
    if shutil.disk_usage(raw).free < needed_space:
        raise DatasetAcquisitionError("D: üzerindeki boş alan güvenli işlem için yetersiz.")

    if not archive_copy.exists():
        _copy_exclusive(source, archive_copy)
        if _sha256_file(archive_copy) != source_hash_before:
            archive_copy.unlink(missing_ok=True)
            raise DatasetAcquisitionError("Arşiv kopyasının SHA-256 değeri kaynakla uyuşmuyor.")

    source_hash_after = _sha256_file(source)
    if source_hash_after != source_hash_before:
        raise DatasetAcquisitionError("Kaynak arşiv işlem sırasında değişti.")

    copied_member_hash = hashlib.sha256()
    copied_member_size = 0
    with zipfile.ZipFile(archive_copy) as archive:
        with archive.open(source_member.filename) as member:
            for chunk in iter(lambda: member.read(COPY_BUFFER_SIZE), b""):
                copied_member_hash.update(chunk)
                copied_member_size += len(chunk)
    extracted_hash = copied_member_hash.hexdigest()
    if extracted_hash != source_member_hash or copied_member_size != source_member_size:
        raise DatasetAcquisitionError("Arşiv kopyasındaki CSV kaynak üyesiyle uyuşmuyor.")

    if dataset_file.exists():
        if _sha256_file(dataset_file) != extracted_hash:
            raise DatasetAcquisitionError("Mevcut CSV arşiv üyesiyle uyuşmuyor; üzerine yazılmadı.")
        csv_stats = inspect_csv(dataset_file)
    else:
        temporary_csv, temporary_hash, temporary_size = _write_member_to_temp(
            archive_copy, source_member.filename, raw
        )
        try:
            if temporary_hash != extracted_hash or temporary_size != source_member.file_size:
                raise DatasetAcquisitionError("Çıkarılan CSV boyutu veya SHA-256 değeri uyuşmuyor.")
            csv_stats = inspect_csv(temporary_csv)
            _copy_exclusive(temporary_csv, dataset_file)
        finally:
            temporary_csv.unlink(missing_ok=True)

    validation_errors = list(csv_stats["validation"]["errors"])
    duplicate_counts = csv_stats["duplicates"]
    conflict_group_count = duplicate_counts["unique_raw_texts_with_multiple_ratings"]
    conflict_row_count = duplicate_counts["rows_in_multiple_rating_text_groups"]
    conflict_extra_row_count = duplicate_counts[
        "rows_beyond_first_in_multiple_rating_text_groups"
    ]
    historical_978_reproduced = 978 in {
        conflict_group_count,
        conflict_row_count,
        conflict_extra_row_count,
    }
    report: dict[str, Any] = {
        "report_schema_version": 1,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_source": {
            "url": OFFICIAL_SOURCE_URL,
            "publisher": PUBLISHER,
            "public_metadata_verified": True,
            "description": (
                "Trendyol.com ürün yorumları ve puanları; Kaggle sayfasına göre web kazıyıcıyla toplanmıştır."
            ),
            "collection_method": "Kaggle sayfasında web scraping olarak açıklanmıştır.",
            "scraper_source_url": SCRAPER_SOURCE_URL,
            "license": "MIT",
            "official_page_version": 1,
            "official_file_name": DATASET_FILENAME,
            "official_displayed_file_size": "16.56 MB",
            "local_archive_identity_confirmed_by_official_checksum": False,
        },
        "acquisition": {
            "source_archive_filename": source.name,
            "project_archive_filename": ARCHIVE_FILENAME,
            "original_archive_size_bytes": source_size,
            "copied_archive_size_bytes": archive_copy.stat().st_size,
            "original_archive_sha256": source_hash_before,
            "copied_archive_sha256": _sha256_file(archive_copy),
            "original_and_copy_sha256_match": source_hash_before == _sha256_file(archive_copy),
            "original_archive_unchanged_during_acquisition": source_hash_before == source_hash_after,
            "archive_members": archive_members,
            "selected_member": source_member.filename,
        },
        "dataset_file": {
            "filename": DATASET_FILENAME,
            "size_bytes": dataset_file.stat().st_size,
            "compressed_member_size_bytes": source_member.compress_size,
            "uncompressed_member_size_bytes": copied_member_size,
            "sha256": _sha256_file(dataset_file),
            "archive_member_sha256": extracted_hash,
            "file_matches_archive_member": _sha256_file(dataset_file) == extracted_hash,
            **csv_stats,
        },
        "historical_proposal_comparison": {
            "source": "Önceki proje önerisinde bildirilen değerler; yerel kaynak olarak bağımsız doğrulanmamış tarihsel beyan.",
            "reported": {
                "reviews": 110180,
                "unique_products": 735,
                "missing_values": 0,
                "sentiment_percentages": {"Olumlu": 89.8, "Olumsuz": 5.4, "Nötr": 4.8},
                "exact_duplicate_rows_beyond_first": 3876,
                "reviews_repeated_with_different_ratings": 978,
            },
            "verified": {
                "reviews": csv_stats["row_count"],
                "unique_products": csv_stats["unique_nonblank_products"],
                "missing_values": csv_stats["missing_values_total"],
                "sentiment_percentages": csv_stats["sentiment_percentages"],
                "exact_duplicate_rows_beyond_first": csv_stats["duplicates"][
                    "exact_duplicate_rows_beyond_first"
                ],
                "unique_raw_texts_with_multiple_ratings": conflict_group_count,
                "rows_in_multiple_rating_text_groups": conflict_row_count,
                "rows_beyond_first_in_multiple_rating_text_groups": conflict_extra_row_count,
            },
            "historical_978_reproduced": historical_978_reproduced,
            "historical_978_explanation": (
                f"Birebir boş olmayan ham review_body için {conflict_group_count} farklı puan "
                f"çakışmalı metin grubu, bu gruplarda {conflict_row_count} satır ve ilk satır "
                f"dışında {conflict_extra_row_count} tekrar vardır. "
                f"{'Bu açık sayımlardan biri 978 değerine eşittir.' if historical_978_reproduced else 'Bu açık sayımların hiçbiri 978 değildir.'} "
                "Başka normalizasyon veya ürün anahtarı tanımları bu temel doğrulamada uygulanmamıştır."
            ),
            "duplicate_counting_definition": (
                "Metin çakışmaları review_body değerinin birebir eşitliğiyle hesaplanır; "
                "boş/yalnızca boşluk içeren metinler dışarıda bırakılır. Puan çakışması "
                "geçerli tamsayı yıldız puanlarındaki farklılıktır; duygu çakışması türetilmiş sınıflardaki farklılıktır."
            ),
        },
        "validation": {
            "status": "passed" if not validation_errors else "failed",
            "errors": validation_errors,
        },
    }
    _write_json_report(report_file, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Yerel Trendyol yorum arşivini güvenle edinir ve doğrular."
    )
    parser.add_argument("--archive", required=True, type=Path, help="Yerel ZIP arşivinin yolu")
    arguments = parser.parse_args(argv)

    try:
        report = acquire_dataset(arguments.archive)
    except DatasetAcquisitionError as error:
        print(f"G02 doğrulaması başarısız: {error}", file=sys.stderr)
        return 2

    dataset = report["dataset_file"]
    print(
        "Doğrulama durumu: "
        f"{report['validation']['status']} · "
        f"{dataset['row_count']} satır · "
        f"{dataset['unique_nonblank_products']} ürün · "
        f"rapor: reports/metrics/{REPORT_FILENAME}"
    )
    return 0 if report["validation"]["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
