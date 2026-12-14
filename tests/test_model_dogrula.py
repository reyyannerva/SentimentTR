"""Model doğrulama betiği: eksik ve bozuk dosyaları doğru bildirir (yalnız sentetik dosyalarla)."""

import hashlib
import importlib.util
import json
from pathlib import Path

from sentimenttr import config

SPEC = importlib.util.spec_from_file_location("model_dogrula", config.PROJECT_ROOT / "scripts" / "model_dogrula.py")
model_dogrula = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(model_dogrula)


def _fake_root(tmp_path: Path, corrupt: bool = False, missing: bool = False) -> Path:
    payload = b"sentetik-agirlik"
    (tmp_path / "reports/metrics").mkdir(parents=True)
    bundle = tmp_path / "artifacts/models/g092/T02/model"
    bundle.mkdir(parents=True)
    if not missing:
        (bundle / "model.safetensors").write_bytes(b"bozuk" if corrupt else payload)
    registry = {"artifact_dir": "artifacts/models/g092/T02",
                "artifact_sha256": {"model/model.safetensors": hashlib.sha256(payload).hexdigest()}}
    (tmp_path / "reports/metrics/final_model_registry.json").write_text(json.dumps(registry), encoding="utf-8")
    return tmp_path


def test_matching_files_pass(tmp_path):
    result = model_dogrula.verify(_fake_root(tmp_path))
    assert result["t02_tamam"] and result["t02"][0]["durum"] == "eşleşiyor"
    assert result["hafif_model"] == "yerleştirilmemiş"


def test_missing_and_corrupt_files_fail(tmp_path):
    missing = model_dogrula.verify(_fake_root(tmp_path / "a", missing=True))
    corrupt = model_dogrula.verify(_fake_root(tmp_path / "b", corrupt=True))
    assert not missing["t02_tamam"] and missing["t02"][0]["durum"] == "eksik"
    assert not corrupt["t02_tamam"] and corrupt["t02"][0]["durum"] == "UYUŞMUYOR"
