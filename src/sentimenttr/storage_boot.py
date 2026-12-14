"""Sanal ortam başlangıç kancası: yazılabilir geçici/önbellek alanlarını proje içine (D:) yönlendirir.

`.venv/Lib/site-packages/zz_sentimenttr_storage.pth` dosyasındaki tek satır
(`import sentimenttr.storage_boot`) bu modülü her Python başlangıcında çalıştırır.
Ağır içe aktarma yapmaz; küresel Windows ayarlarını değiştirmez, yalnızca süreç ortamını ayarlar.
Kurulum: `python -m sentimenttr.storage_boot --install`
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TMP = PROJECT_ROOT / ".tmp"
CACHE = PROJECT_ROOT / ".cache"
TARGETS = {
    "TMP": TMP,
    "TEMP": TMP,
    "TMPDIR": TMP,
    "JOBLIB_TEMP_FOLDER": TMP / "joblib",
    "PIP_CACHE_DIR": TMP / "pip-cache",
    "MPLCONFIGDIR": TMP / "matplotlib",
    "PYTHONPYCACHEPREFIX": TMP / "pycache",
    "HF_HOME": CACHE / "huggingface",
    "TORCH_HOME": CACHE / "torch",
    "XDG_CACHE_HOME": CACHE,
}


def apply() -> dict[str, str]:
    for key, path in TARGETS.items():
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        os.environ[key] = str(path)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    tempfile.tempdir = str(TMP)
    sys.pycache_prefix = str(TARGETS["PYTHONPYCACHEPREFIX"])
    return {key: os.environ[key] for key in TARGETS if key in os.environ}


def install() -> Path:
    """Kancayı mevcut sanal ortama kurar (`.pth` + `pip.ini`)."""
    import sysconfig

    site = Path(sysconfig.get_paths()["purelib"])
    pth = site / "zz_sentimenttr_storage.pth"
    pth.write_text("import sentimenttr.storage_boot\n", encoding="utf-8")
    pip_ini = Path(sys.prefix) / "pip.ini"
    pip_ini.write_text(f"[global]\ncache-dir = {TARGETS['PIP_CACHE_DIR']}\n", encoding="utf-8")
    return pth


if os.environ.get("SENTIMENTTR_DISABLE_STORAGE_BOOT") != "1":
    apply()


if __name__ == "__main__" and "--install" in sys.argv:
    print(f"Kanca kuruldu: {install()}")
