"""Proje genelinde kullanılan yollar ve sabitler.

Tüm modüller dosya yollarını buradan alır; böylece notebooklar,
testler ve Streamlit uygulaması aynı konumları kullanır.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DATABASE_DIR = DATA_DIR / "database"
DB_PATH = DATABASE_DIR / "reviews.db"

SQL_DIR = PROJECT_ROOT / "sql"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Tüm rastgele işlemler (veri ayrımı, modeller, örnekleme) bu tohumu kullanır.
RANDOM_SEED = 42
# Proje-yerel yazılabilir alanlar (C: sürücüsü dolu olduğu için tümü D: altındaki projede).
LOCAL_TMP_DIR = PROJECT_ROOT / ".tmp"


def configure_local_storage() -> dict[str, str]:
    """Bu süreç ve alt süreçleri için geçici/önbellek dizinlerini proje içine yönlendirir.

    Küresel Windows ayarlarını değiştirmez; yalnızca çalışan Python sürecini etkiler.
    """
    import os
    import sys
    import tempfile

    targets = {
        "TMP": LOCAL_TMP_DIR,
        "TEMP": LOCAL_TMP_DIR,
        "TMPDIR": LOCAL_TMP_DIR,
        "JOBLIB_TEMP_FOLDER": LOCAL_TMP_DIR / "joblib",
        "PIP_CACHE_DIR": LOCAL_TMP_DIR / "pip-cache",
        "MPLCONFIGDIR": LOCAL_TMP_DIR / "matplotlib",
        "PYTHONPYCACHEPREFIX": LOCAL_TMP_DIR / "pycache",
    }
    for key, path in targets.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    tempfile.tempdir = str(LOCAL_TMP_DIR)
    sys.pycache_prefix = str(targets["PYTHONPYCACHEPREFIX"])
    return {key: str(path) for key, path in targets.items()}
