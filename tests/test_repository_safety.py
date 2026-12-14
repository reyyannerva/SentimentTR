"""Depo güvenliği testleri: hassas dosyaların git'e girmesini engeller."""

import json
import shutil
import subprocess

import pytest

from sentimenttr import config

MUST_BE_IGNORED = [
    ".venv/Scripts/python.exe",
    ".tmp/x.whl",
    "data/raw/trendyol.csv",
    "data/raw/trendyol.csv.zip",
    "data/processed/train.parquet",
    "data/processed/reviews_cleaned.csv",
    "data/database/reviews.db",
    "artifacts/models/best_model.joblib",
    "kaggle.json",
    ".kaggle/access_token",
    ".env",
    "private_academic_document.pdf",
    "personal_notes.docx",
    "reports/manual_review/ornekler.csv",
    "src/sentimenttr/__pycache__/config.cpython-312.pyc",
    "notebooks/.ipynb_checkpoints/x.ipynb",
]

MUST_BE_TRACKABLE = [
    "src/sentimenttr/config.py",
    "sql/s1_rating_counts.sql",
    "reports/metrics/validation_results.csv",
    "docs/veri_sozlugu.md",
    "README.md",
    ".vscode/settings.json",
    "data/raw/.gitkeep",
]


def _git_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path],
        cwd=config.PROJECT_ROOT,
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (config.PROJECT_ROOT / ".git").exists(),
    reason="git deposu yok",
)


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_sensitive_paths_are_ignored(path):
    assert _git_ignored(path), f"{path} git tarafından yok sayılmalı"


@pytest.mark.parametrize("path", MUST_BE_TRACKABLE)
def test_project_paths_are_trackable(path):
    assert not _git_ignored(path), f"{path} sürüm kontrolüne girebilmeli"


def test_committed_notebooks_have_no_outputs():
    # Notebook çıktıları ham yorum metni içerebilir; depoya çıktısız girmeli.
    for nb_path in config.NOTEBOOKS_DIR.glob("*.ipynb"):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            assert not cell.get("outputs"), f"{nb_path.name} çıktı içeriyor"
