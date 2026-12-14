"""G35 Colab defteri ve paketi için statik doğrulama (defter çalıştırılmaz; GPU eğitimi iddia edilmez)."""

from __future__ import annotations

import ast
import json
import re
import zipfile
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "05_ileri_model_optimizasyonu_colab.ipynb"
MANIFEST = ROOT / "data" / "export" / "sentimenttr_g35_colab_paketi.manifest.json"


@pytest.fixture(scope="module")
def notebook():
    if not NB.exists():
        pytest.skip("Defter üretilmemiş.")
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    return nb


def _code(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def test_notebook_is_valid_and_has_no_outputs(notebook):
    assert notebook.metadata["accelerator"] == "GPU"
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None


def test_every_code_cell_parses(notebook):
    for src in _code(notebook):
        ast.parse("\n".join(line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))))


def test_notebook_sections_and_safe_default(notebook):
    text = "\n".join(c.source for c in notebook.cells)
    for n in range(1, 16):
        assert re.search(rf"## {n}[\.–\- ]|## \d+–{n}\.|## {n}–\d+\.", text), f"Bölüm {n} eksik"
    assert 'PROFIL = "SMOKE_TEST"' in text
    assert "DRIVE_KULLAN = False" in text
    assert "GPU bulunamadı" in text
    assert "henüz yapılmamıştır" in text      # GPU eğitimi yapıldı iddiası yok


def test_notebook_imports_exist_in_package(notebook):
    from sentimenttr.research import colab_package

    shipped = {Path(p).stem for p in colab_package.SOURCE_FILES}
    for src in _code(notebook):
        for mod in re.findall(r"from sentimenttr\.research import ([\w, ]+)", src):
            for name in [m.strip().split(" as ")[0] for m in mod.split(",")]:
                assert name in shipped, name


def test_notebook_references_valid_profiles_and_functions(notebook):
    from sentimenttr.research import experiments, figures, result_import, runner

    text = "\n".join(_code(notebook))
    for fn in re.findall(r"runner\.(\w+)\(", text):
        assert hasattr(runner, fn), fn
    for fn in re.findall(r"result_import\.(\w+)\(", text):
        assert hasattr(result_import, fn), fn
    for fn in re.findall(r"figures\.(\w+)\(", text):
        assert hasattr(figures, fn), fn
    for profile in re.findall(r"\b([A-Z_]{6,})\b", text):
        if profile in {"SMOKE_TEST", "QUICK_PILOT", "PRIORITY_EXPERIMENTS", "FULL_TRAINING", "CONFIRMATION"}:
            assert profile in experiments.PROFILES


def test_notebook_expects_current_package_hash(notebook):
    if not MANIFEST.exists():
        pytest.skip("Paket yok.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    zip_path = ROOT / manifest["zip"]
    import hashlib

    actual = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert manifest["zip_sha256"] == actual
    assert actual in "\n".join(_code(notebook)), "Defterdeki beklenen paket SHA-256 güncel değil"


def test_package_sources_match_repository():
    """Paketteki kaynak dosyalar depodakiyle aynı olmalı (eski kodla Colab'da koşmayı engeller)."""
    if not MANIFEST.exists():
        pytest.skip("Paket yok.")
    from sentimenttr.research import colab_package

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with zipfile.ZipFile(ROOT / manifest["zip"]) as z:
        for rel in colab_package.SOURCE_FILES:
            assert z.read(f"src/sentimenttr/{rel}") == (ROOT / "src" / "sentimenttr" / rel).read_bytes(), rel
