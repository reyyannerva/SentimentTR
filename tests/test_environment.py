"""Ortam duman testi (G01).

Yalnızca sentetik metin kullanır; gerçek veri setine dokunmaz.
"""

import importlib
import sqlite3
import sys
from pathlib import Path

import pytest

from sentimenttr import config

SYNTHETIC_TR = "Çok güzel ürün, IŞIK ve İğne değil; şık ama pahalı ğüşıöç"

REQUIRED_PACKAGES = [
    "numpy", "scipy", "pandas", "sklearn", "joblib", "matplotlib",
    "seaborn", "streamlit", "pytest", "ipykernel", "nbconvert",
    "nbclient", "nbformat", "kagglehub",
]


# `devenv` işaretli testler geliştirme makinesinin kimliğini (proje .venv'i ve "sentimenttr" Jupyter çekirdeği)
# denetler; ayrı bir temiz ortamda tasarım gereği başarısız olurlar. Temiz ortamda `pytest -m "not devenv"` ile
# taşınabilir paket testleri çalıştırılır; geliştirme ortamında varsayılan `pytest` bunları da çalıştırır.
@pytest.mark.devenv
def test_interpreter_is_project_venv():
    assert sys.version_info[:2] == (3, 12)
    assert sys.prefix != sys.base_prefix, "sanal ortam etkin değil"
    venv = (config.PROJECT_ROOT / ".venv").resolve()
    assert Path(sys.prefix).resolve() == venv


@pytest.mark.devenv  # geliştirme makinesine özgü depolama kuralı (proje D: sürücüsünde)
def test_project_is_on_d_drive():
    assert str(config.PROJECT_ROOT).upper().startswith("D:\\")


def test_project_package_is_editably_installed():
    import sentimenttr

    assert Path(sentimenttr.__file__).resolve().is_relative_to(config.PROJECT_ROOT)


@pytest.mark.parametrize("name", REQUIRED_PACKAGES)
def test_required_package_imports(name):
    importlib.import_module(name)


def test_utf8_file_roundtrip(tmp_path):
    path = tmp_path / "ornek.txt"
    path.write_text(SYNTHETIC_TR, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == SYNTHETIC_TR


def test_python_default_lower_is_not_turkish_aware():
    # Belgelenmiş davranış: Python'un lower() fonksiyonu Türkçeye duyarlı değildir.
    # G04'te özel eşleme (İ→i, I→ı) bu nedenle gereklidir.
    assert "I".lower() == "i"
    assert "İ".lower() != "i"


def test_sqlite_turkish_roundtrip():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (metin TEXT)")
    con.execute("INSERT INTO t VALUES (?)", (SYNTHETIC_TR,))
    (value,) = con.execute("SELECT metin FROM t").fetchone()
    con.close()
    assert value == SYNTHETIC_TR


def test_sparse_tfidf_word_and_char():
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    docs = ["çok güzel ürün", "hiç beğenmedim", "fena değil", "beğendim teşekkürler"]
    labels = ["olumlu", "olumsuz", "notr", "olumlu"]
    for vec in (
        TfidfVectorizer(analyzer="word"),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
    ):
        X = vec.fit_transform(docs)
        assert sparse.issparse(X)
        LogisticRegression(max_iter=200).fit(X, labels)
    char_vocab = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 2)).fit(docs).vocabulary_
    assert "ğe" in char_vocab  # Türkçe karakterler korunur


def test_matplotlib_turkish_figure(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.bar(["Olumsuz", "Nötr", "Olumlu"], [1, 2, 3])
    ax.set_title("Sınıf Dağılımı — şğüıöç")
    out = tmp_path / "sekil.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.stat().st_size > 0


@pytest.mark.devenv
def test_notebook_execution_with_project_kernel():
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager

    kernel_spec = KernelSpecManager().get_kernel_spec("sentimenttr")
    assert kernel_spec.display_name == "Python 3.12 (SentimentTR)"
    assert Path(kernel_spec.argv[0]).resolve() == Path(sys.executable).resolve()

    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell("import sentimenttr, sys\nprint('Türkçe: ğüşıöç', sys.prefix)"))
    NotebookClient(nb, timeout=120, kernel_name="sentimenttr").execute()
    text = nb.cells[0].outputs[0]["text"]
    assert "Türkçe: ğüşıöç" in text
    assert ".venv" in text


def test_notebook_execution_with_current_interpreter():
    """Taşınabilir karşılık: etkin ortamın kendi ipykernel çekirdeğiyle defter çalıştırma (her ortamda geçmeli)."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell("import sentimenttr, sys\nprint('Türkçe: ğüşıöç', sys.version_info[:2])"))
    NotebookClient(nb, timeout=120, kernel_name="python3").execute()
    text = nb.cells[0].outputs[0]["text"]
    assert "Türkçe: ğüşıöç" in text
