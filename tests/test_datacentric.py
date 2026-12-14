"""G58–G70 veri odaklı araştırma katmanı testleri."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentimenttr.datacentric import etiket as L
from sentimenttr.datacentric import insan as H
from sentimenttr.datacentric import onisleme as O


# ------------------------------------------------------------------------------------------- Confident Learning


def test_confident_joint_matches_hand_computation():
    p = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.6, 0.3, 0.1]])
    y = np.array([0, 1, 2, 2, 1])
    t = L.thresholds(p, y)
    assert np.allclose(t, [0.9, 0.5, 0.45])
    C = L.confident_joint(p, y)
    # örnek 3 (etiket 2) Nötr eşiğini (0,5) aşıyor ve Olumlu eşiğini (0,45) aşmıyor → C[2,1]
    # örnek 4 (etiket 1): yalnız sınıf 0 değil (0,6 < 0,9) — hiçbir eşik aşılmıyor → sayılmaz
    assert C.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    flags, info = L.find_issues(p, y)
    assert flags[3] and not flags[0] and not flags[2]
    assert np.isclose(np.sum(info["Q"]), 1.0, atol=1e-4)


def test_find_issues_detects_planted_label_flips():
    rng = np.random.default_rng(0)
    n = 3000
    y_true = rng.choice(3, n, p=[0.2, 0.2, 0.6])
    p = np.full((n, 3), 0.05)
    p[np.arange(n), y_true] = 0.9
    p = p / p.sum(1, keepdims=True)
    y = y_true.copy()
    flip = rng.choice(n, 150, replace=False)
    y[flip] = (y[flip] + 1) % 3
    flags, _ = L.find_issues(p, y)
    assert flags[flip].mean() > 0.95
    assert flags[np.setdiff1d(np.arange(n), flip)].mean() < 0.01


# ------------------------------------------------------------------------------------------- ön işleme görünümleri


@pytest.mark.parametrize("view", list(O.VIEWS))
def test_views_are_deterministic_and_nonempty(view):
    s = "Ürün GÜZEL ama kargo çoook geç geldi!!! 👎"
    assert O.VIEWS[view](s) == O.VIEWS[view](s)
    assert O.VIEWS[view](s).strip()


def test_turkish_lowercase_and_signal_preservation():
    assert O.p2("IŞIK İyi") == "ışık iyi"
    assert O.p5("çoook güzeeel") == "çok <UZAT> güzel <UZAT>"
    assert "emj_basparmak_asagi" in O.p6("berbat 👎")
    assert "<UNLEM3>" in O.p7("rezalet!!!!")
    p8 = O.p8("iyi değil, hiç beğenmedim")
    assert "iyi_NEG" in p8 and "<OLUMSUZ>" in p8 and "<OLUMSUZ_EK>" in p8
    assert O.p10("güzel ama dar").endswith("<KARSIT> ama dar")
    # olumsuzluk eki: "beğendim" olumsuz değildir
    assert "<OLUMSUZ_EK>" not in O.p8("çok beğendim")


def test_linguistic_features_do_not_use_labels():
    f = O.linguistic_features(pd.Series(["Hiç beğenmedim!!", "Güzel ama pahalı 😍"]))
    assert f.loc[0, "neg_word"] == 1 and f.loc[0, "neg_suffix"] == 1 and f.loc[1, "contrast"] == 1
    assert f.loc[1, "emoji"] == 1
    assert not {"rating", "label", "label_id", "review_rating"} & set(f.columns)


# ------------------------------------------------------------------------------------------- insan doğrulama


def _queue():
    return pd.DataFrame({"kuyruk": "A_temsili", "sira": [1, 2], "review_id": ["r1", "r2"], "urun_adi": ["u", "u"],
                         "yorum_metni": ["iyi", "kötü"], "_gizli_ozgun_yildiz": [5, 3],
                         "_gizli_ozgun_etiket": ["Olumlu", "Nötr"], "_gizli_model_tahmini": ["Olumlu", "Olumsuz"],
                         "_gizli_model_oz_guven": [0.9, 0.1], "_gizli_oneri_kategori": ["x", "y"]})


def test_blind_view_hides_rating_label_and_prediction():
    b = H.blind(_queue())
    assert not [c for c in b.columns if c.startswith("_gizli_")]
    assert {"review_id", "urun_adi", "yorum_metni"} <= set(b.columns)


def test_annotation_roundtrip_reveal_and_validation(tmp_path):
    q = _queue()
    path = tmp_path / "a.csv"
    base = {"kuyruk": "A_temsili", "etiketleyen": "t", "algilanan_memnuniyet": "3", "karisik_duygu": False,
            "belirsiz": False, "yetersiz_bilgi": False, "ironi": False, "guven": 4, "gerekce": "test"}
    H.save_annotation(path, q, {**base, "review_id": "r1", "dilsel_duygu": "Olumlu"})
    assert not H.reveal_allowed(q, H.load_annotations(path))
    H.save_annotation(path, q, {**base, "review_id": "r2", "dilsel_duygu": "Olumsuz"})
    H.save_annotation(path, q, {**base, "review_id": "r2", "dilsel_duygu": "Nötr"})  # güncelleme
    ann = H.load_annotations(path)
    assert len(ann) == 2 and H.reveal_allowed(q, ann)
    r = H.star_vs_human(q, ann)
    assert r["n"] == 2 and r["ham_uyum"] == 1.0
    with pytest.raises(H.AnnotationError):
        H.save_annotation(path, q, {**base, "review_id": "yok", "dilsel_duygu": "Olumlu"})
    with pytest.raises(H.AnnotationError):
        H.save_annotation(path, q, {**base, "review_id": "r1", "dilsel_duygu": "Harika"})
    with pytest.raises(H.AnnotationError):
        H.annotation_path("../kötü ad", "A_temsili")


def test_cohen_kappa_known_values():
    assert H.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(H.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-12
    t = H.effort_table()
    assert list(t["kayıt"]) == [60, 150, 300, 500]


# ------------------------------------------------------------------------------------------- veri yükleyici


def test_research_frames_have_no_test_split_and_align():
    from sentimenttr.datacentric import veri

    if not veri.PACKAGE.exists() or not veri.PROCESSED.exists():
        pytest.skip("yerel veri yok")
    F = veri.load_research_frames()
    assert set(F) == {"fit", "dev", "val"}
    assert sum(len(f) for f in F.values()) == 74409 + 15949
    assert all("test" not in set(f["split"]) for f in F.values())
    assert not set(F["fit"]["group"]) & set(F["dev"]["group"])
    folds = veri.internal_folds(F["fit"].head(3000), k=3, by="product_id")
    sub = F["fit"].head(3000)
    for k in range(3):
        assert not set(sub["product_id"][folds == k]) & set(sub["product_id"][folds != k])
