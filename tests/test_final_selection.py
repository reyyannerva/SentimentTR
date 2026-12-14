import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from sentimenttr import config
from sentimenttr import final_selection as fs


def test_fast_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    assert np.allclose(fs.fast_f1(y, p), f1_score(y, p, labels=[0, 1, 2], average=None))


def test_paired_group_bootstrap_is_deterministic_and_detects_clear_difference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 600)
    good = np.where(rng.random(600) < 0.9, y, (y + 1) % 3)
    bad = np.where(rng.random(600) < 0.5, y, (y + 1) % 3)
    groups = np.arange(600) // 2  # iki kayıtlık gruplar birlikte örneklenir
    a = fs.paired_group_bootstrap(y, {"A": good, "B": bad}, groups, reference="A", reps=200)
    b = fs.paired_group_bootstrap(y, {"A": good, "B": bad}, groups, reference="A", reps=200)
    assert a == b
    low, high = a["differences"]["A-B"]["macro_f1_ci95"]
    assert 0 < low < high
    same = fs.paired_group_bootstrap(y, {"A": good, "C": good.copy()}, groups, reference="A", reps=100)
    assert same["differences"]["A-C"]["macro_f1_ci95"] == [0.0, 0.0]


def test_verify_frozen_artifacts_rejects_tampering(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "w.bin").write_bytes(b"weights")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    registry = {"artifact_dir": "bundle", "artifact_sha256": {"w.bin": fs._sha256_file(bundle / "w.bin")}}
    assert fs.verify_frozen_artifacts(registry) == bundle
    (bundle / "w.bin").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="doğrulanamadı"):
        fs.verify_frozen_artifacts(registry)


def test_committed_registry_is_consistent_when_present():
    if not fs.REGISTRY_PATH.exists():
        pytest.skip("Nihai kayıt henüz oluşturulmadı.")
    registry = json.loads(fs.REGISTRY_PATH.read_text(encoding="utf-8"))
    assert registry["split"]["assignment_fingerprint"] == "4aa0b26ace49a6302b1837cd9b7bd46579a6a6fc4d61797593b238081a7f7aaa"
    assert registry["test_partition_accessed_before_freeze"] is False
    assert registry["label_map"] == {"Olumsuz": 0, "Nötr": 1, "Olumlu": 2}
    assert not any(":" in v for v in (registry["artifact_dir"], registry["lightweight_alternative"]["artifact_dir"]))
