"""G81 analiz yardımcılarının regresyon testleri.

Testler yalnız bellekte üretilen sentetik KOD testi verisi kullanır; gerçek insan etiketi okunmaz, üretilmez, yazılmaz.
"""

from __future__ import annotations

import importlib.util
import math
import sys

import numpy as np
import pytest

from sentimenttr import config


@pytest.fixture(scope="module")
def g81():
    name = "g81_etiketleme_analizi"
    spec = importlib.util.spec_from_file_location(name, config.PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SHARE = {1: 0.04, 2: 0.02, 3: 0.05, 4: 0.12, 5: 0.77}


def test_satisfaction_parsing_and_class_mapping(g81):
    assert g81.sat_value("1 — çok memnuniyetsiz") == 1.0
    assert g81.sat_value("5 — çok memnun") == 5.0
    assert g81.sat_value("3") == 3.0
    assert math.isnan(g81.sat_value("Karar verilemiyor"))
    assert [g81.sat_class(v) for v in (1.0, 2.0, 3.0, 4.0, 5.0)] == ["Olumsuz", "Olumsuz", "Nötr", "Olumlu", "Olumlu"]
    assert g81.sat_class(float("nan")) is None


def test_wilson_interval_is_clipped_to_unit_range(g81):
    assert g81.wilson(0, 60)[0] == 0.0
    assert g81.wilson(60, 60)[1] == 1.0
    lo, hi = g81.wilson(16, 60)
    assert lo < 16 / 60 < hi
    assert g81.wilson(0, 0) is None


def test_star_weights_reproduce_natural_share(g81):
    stars = np.repeat([1, 2, 3, 4, 5], 12)
    w = g81.star_weights(stars, SHARE)
    assert w.sum() == pytest.approx(len(stars))
    for s, p in SHARE.items():
        assert w[stars == s].sum() / w.sum() == pytest.approx(p / sum(SHARE.values()))


def test_compare_perfect_and_excludes_undecidable(g81):
    rng = np.random.default_rng(0)
    stars = np.repeat([1, 2, 3, 4, 5], 4)
    ref = np.array(["Olumsuz"] * 8 + ["Nötr"] * 4 + ["Olumlu"] * 8, dtype=object)
    out = g81.compare(ref, ref.copy(), stars, SHARE, rng, n_boot=50)
    assert out["uyum"] == 1.0 and out["cohen_kappa"] == 1.0 and out["macro_f1"] == 1.0
    ref2 = ref.copy()
    ref2[0] = "Karar verilemiyor"
    out2 = g81.compare(ref2, ref.copy(), stars, SHARE, rng, n_boot=50)
    assert out2["n"] == 19 and out2["dışlanan"] == 1


def test_compare_confusion_orientation_rows_are_reference(g81):
    rng = np.random.default_rng(1)
    stars = np.repeat([1, 2, 3], 2)
    ref = np.array(["Nötr", "Nötr", "Nötr", "Olumsuz", "Olumlu", "Olumlu"], dtype=object)
    pred = np.array(["Olumsuz", "Nötr", "Nötr", "Olumsuz", "Olumlu", "Olumlu"], dtype=object)
    out = g81.compare(ref, pred, stars, SHARE, rng, n_boot=20)
    cm = out["karışıklık_matrisi"]["değerler"]
    assert cm[1] == [1, 2, 0]  # insan Nötr satırı: 1 Olumsuz, 2 Nötr
    assert out["sınıf"]["Nötr"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["sınıf"]["Olumsuz"]["precision"] == pytest.approx(0.5)


def test_mask_removes_personal_and_health_details(g81):
    t = g81.mask("@ayse beni aradı 0532 111 22 33, boy 160 84kg, hamileyim, kotex aldım")
    for leak in ("ayse", "0532", "160", "84kg", "hamile", "kotex"):
        assert leak not in t.lower()
    assert len(g81.mask("a" * 500)) <= 220
