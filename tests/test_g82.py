"""G82 — parça bölütleme, damıtma hedefleri ve parça özellikleri (model/veri yüklemez)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def g82():
    spec = importlib.util.spec_from_file_location("g82", ROOT / "scripts" / "g82_son_arastirma.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g82"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_segments_contrast_and_sentence(g82):
    s = g82.segments("Kumaşı çok güzel ama beden küçük geldi. Kargo hızlıydı")
    assert s == ["Kumaşı çok güzel", "ama beden küçük geldi.", "Kargo hızlıydı"]


def test_segments_single_and_short_merge(g82):
    assert g82.segments("çok güzel") == ["çok güzel"]
    # "ama" tek sözcüklü parça olarak kalmaz; komşusuyla birleşir
    assert all(len(p.split()) >= 2 for p in g82.segments("güzel. ama. iade ettim"))
    # bağlaç sözcük içinde eşleşmez (ör. "amazon", "ancakk" değil "ancak")
    assert len(g82.segments("amazon siparişi geldi")) == 1


def test_segments_ragmen(g82):
    s = g82.segments("Fiyatı yüksek olmasına rağmen aldım çok memnunum")
    assert len(s) == 2 and s[0].endswith("rağmen")


def test_soften_and_targets(g82):
    p = np.array([[0.8, 0.15, 0.05]])
    q = g82.soften(p, 2.0)
    assert q.sum() == pytest.approx(1.0) and q[0, 0] < 0.8 and q[0, 2] > 0.05
    y = np.array([0, 1, 2])
    teacher = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.05, 0.45, 0.5]])
    T, w = g82.dev_targets("sert", y, teacher)
    assert np.array_equal(T, np.eye(3)[y])
    T, _ = g82.dev_targets("sinif_duyarli_kd", y, teacher)
    assert np.array_equal(T[0], [1, 0, 0])            # Nötr sınırında değil → sert
    assert T[1] == pytest.approx(0.5 * np.eye(3)[1] + 0.5 * teacher[1])  # etiket Nötr → karışım
    assert np.allclose(T.sum(1), 1) and (w > 0).all()
    with pytest.raises(ValueError):
        g82.dev_targets("bilinmeyen", y, teacher)


def test_segment_features_single_vs_multi(g82):
    full = np.array([[2.0, 0.0, -2.0], [0.0, 0.0, 3.0]])
    seg = np.array([[3.0, 0.0, -3.0], [-3.0, 0.0, 3.0]])  # kayıt 1: önce olumsuz, sonra olumlu
    owner = np.array([1, 1])
    F, names = g82.segment_features(full, seg, owner)
    assert F.shape == (2, len(names))
    c, flip, multi = names.index("catisma"), names.index("ilk_son_farkli"), names.index("cok_parcali")
    assert F[0, multi] == 0 and F[0, flip] == 0
    assert F[1, multi] == 1 and F[1, flip] == 1 and F[1, c] > 0.8


def test_no_human_labels_in_training_path(g82):
    """A60 etiketleri yalnız teşhiste kullanılır: eğitim fonksiyonları insan etiketini almaz."""
    import inspect

    for fn in (g82.run_student, g82.dev_targets, g82.train_head, g82.segment_features):
        src = inspect.getsource(fn)
        assert "human" not in src and "dilsel_duygu" not in src
