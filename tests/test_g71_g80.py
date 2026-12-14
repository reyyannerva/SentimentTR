"""G71–G80 regresyon testleri: üst-düzey birleştiriciler, sızıntı denetimi, insan analizi altyapısı.

Testlerde kullanılan etiket dosyaları yalnız geçici dizinde üretilen KOD testi verileridir; gerçek insan etiketi değildir
ve depoya yazılmaz.
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from sentimenttr import config
from sentimenttr.datacentric import meta as MT


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pairwise_coupling_recovers_consistent_probabilities():
    p = np.random.default_rng(0).dirichlet([1, 1, 1], size=50)
    r = {(i, j): p[:, i] / (p[:, i] + p[:, j]) for i, j in MT.PAIRS}
    assert np.allclose(MT.pairwise_coupling(r), p, atol=1e-6)


def test_pairwise_coupling_is_on_simplex_for_inconsistent_inputs():
    rng = np.random.default_rng(1)
    r = {k: rng.uniform(0, 1, 40) for k in MT.PAIRS}
    q = MT.pairwise_coupling(r)
    assert (q >= 0).all() and np.allclose(q.sum(1), 1)


def test_reliability_weights_preserve_class_totals_and_never_drop_records():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 400)
    w = MT.reliability_weights(rng.dirichlet([1, 1, 1], 400), y)
    for c in range(3):
        assert w[y == c].sum() == pytest.approx((y == c).sum())
    assert (w > 0).all()


def test_soft_targets_keep_single_label_groups_and_total_weight():
    X = np.arange(12, dtype=float)[:, None]
    y = np.array([0, 0, 1, 2, 1, 1, 2, 2, 0, 1, 2, 0])
    g = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7])
    Xs, ys, ws = MT.soft_target_rows(X, y, g)
    assert ws.sum() == pytest.approx(len(y))
    # grup 0 tek etiketli (0,0): yalnız sınıf 0 satırları, ağırlık 1
    rows0 = Xs[:, 0] < 2
    assert set(ys[rows0]) == {0} and np.allclose(ws[rows0], 1)
    # grup 1 çelişkili (1,2): her kayıt 0,5 / 0,5
    rows1 = (Xs[:, 0] >= 2) & (Xs[:, 0] < 4)
    assert sorted(ws[rows1].round(2).tolist()) == [0.5, 0.5, 0.5, 0.5]


def test_class_wise_blend_weights_are_on_simplex():
    rng = np.random.default_rng(3)
    L = np.log(np.hstack([rng.dirichlet([1, 1, 1], 200) for _ in range(3)]))
    y = rng.integers(0, 3, 200)
    b = MT.ClassWiseBlend(3).fit(L, y)
    W = b.weights()
    assert (W >= 0).all() and np.allclose(W.sum(0), 1)
    assert np.allclose(b.predict_proba(L).sum(1), 1)


def test_crossfit_weight_fn_sees_only_training_indices():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, 3))
    y = rng.integers(0, 3, 120)
    folds = np.arange(120) % 4
    seen = []

    def wfn(Xtr, ytr, idx):
        seen.append(set(idx.tolist()))
        return np.ones(len(ytr))

    MT.crossfit(X, y, folds, MT.lr_fit(1.0), MT.proba_apply, wfn)
    for k, s in enumerate(seen):
        assert not (s & set(np.where(folds == k)[0].tolist()))


def test_gated_experts_fall_back_when_region_lacks_a_class():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 3))
    X[:, 2] = (np.arange(200) < 20).astype(float)  # kapı=1 bölgesi yalnız 20 kayıt
    y = rng.integers(0, 3, 200)
    m = MT.GatedExperts(2, 1.0).fit(X, y)
    assert 1 not in m.exp
    assert np.allclose(m.predict_proba(X).sum(1), 1)


def test_meta_features_do_not_depend_on_labels_and_have_named_columns():
    rng = np.random.default_rng(6)
    L = [np.log(rng.dirichlet([1, 1, 1], 30)) for _ in range(4)]
    F, names = MT.meta_features(L, np.log(rng.dirichlet([1] * 5, 30)))
    assert F.shape == (30, len(names)) and "disagree" in names and "exp_star" in names
    assert np.isfinite(F).all()


@pytest.fixture()
def g76(tmp_path, monkeypatch):
    from sentimenttr.datacentric import insan as H

    mod = _script("g76_insan_analizi")
    monkeypatch.setattr(H, "QUEUE_DIR", tmp_path)
    monkeypatch.setattr(mod, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(mod, "natural_star_share", lambda: {1: .05, 2: .02, 3: .05, 4: .1, 5: .78})
    return mod, H, tmp_path


def _queue(H, name, n=10):
    q = pd.DataFrame({"kuyruk": name, "sira": range(1, n + 1), "review_id": [f"r{i}" for i in range(n)],
                      "urun_adi": "u", "yorum_metni": "t", "_gizli_ozgun_yildiz": [1 + i % 5 for i in range(n)],
                      "_gizli_ozgun_etiket": [("Olumsuz", "Olumsuz", "Nötr", "Olumlu", "Olumlu")[i % 5] for i in range(n)],
                      "_gizli_model_tahmini": "Olumlu", "_gizli_model_oz_guven": 0.5, "_gizli_oneri_kategori": "x"})
    q.to_csv(H.queue_path(name), index=False, encoding="utf-8-sig")
    return q


def test_g76_reports_nothing_without_annotations(g76):
    mod, H, _ = g76
    out = mod.analyse()
    assert out["durum"] == "bekleniyor" and "kuyruklar" not in out


def test_g76_rates_parse_annotator_names_with_underscores(g76):
    mod, H, tmp = g76
    q = _queue(H, "A60_oncelikli")
    for a in ("ayse_k", "b2"):
        p = H.annotation_path(a, "A60_oncelikli")
        for rid in q["review_id"]:
            H.save_annotation(p, q, {"kuyruk": "A60_oncelikli", "review_id": rid, "etiketleyen": a,
                                     "dilsel_duygu": "Olumlu", "algilanan_memnuniyet": "4", "guven": 3})
    out = mod.analyse()
    rep = out["kuyruklar"]["A60_oncelikli"]
    assert rep["etiketleyenler"] == ["ayse_k", "b2"]
    r = rep["ayse_k"]
    assert r["n"] == 10
    # yıldız etiketi Olumlu olmayan 6 kayıt insan "Olumlu" ile uyuşmaz
    assert r["yıldız_metin_uyuşmazlığı"]["k"] == 6 and r["model_hatası_insana_göre"]["k"] == 0
    assert rep["etiketleyiciler_arası"]["dilsel_duygu"]["yüzde_uyum"] == 1.0


def test_g76_targeted_queue_is_not_used_for_prevalence(g76):
    mod, H, _ = g76
    q = _queue(H, "B_hedefli", 5)
    p = H.annotation_path("x", "B_hedefli")
    H.save_annotation(p, q, {"kuyruk": "B_hedefli", "review_id": "r0", "etiketleyen": "x", "dilsel_duygu": "Nötr",
                             "algilanan_memnuniyet": "3", "guven": 2})
    rep = mod.analyse()["kuyruklar"]["B_hedefli"]
    assert rep["yaygınlık_tahmini_geçerli"] is False
    assert "doğal_yıldız_dağılımına_ağırlıklı" not in rep["x"]["yıldız_metin_uyuşmazlığı"]


def test_wilson_interval_bounds():
    mod = _script("g76_insan_analizi")
    lo, hi = mod.wilson(5, 50)
    assert 0 < lo < 0.1 < hi < 0.25
    assert mod.wilson(0, 0) is None


@pytest.mark.skipif(not config.DB_PATH.exists(), reason="Yerel veri/artefakt yok.")
def test_g80_lab_page_shows_research_section_with_test_kept_separate():
    from streamlit.testing.v1 import AppTest

    script = ("from sentimenttr.app import ui\nfrom sentimenttr.app.views import lab\n"
              "ui.apply_theme()\nlab.render()\n")
    app = AppTest.from_string(script, default_timeout=240).run()
    assert not app.exception, app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "G71–G80" in text and "bağımsız test" in text and "T02 olarak kalır" in text
    assert any("Model (validation)" in str(df.value.columns.tolist()) for df in app.dataframe)


def test_g80_summary_keeps_test_value_separate_from_validation_candidates():
    import json

    d = json.loads((config.PROJECT_ROOT / "reports" / "metrics" / "g71_g80_ozet.json").read_text(encoding="utf-8"))
    assert set(d["t02_test"]) == {"macro_f1", "accuracy", "macro_recall"}
    assert all("test" not in r["model"].lower() for r in d["karşılaştırma_validation"])
    assert d["karar"] == "T02 korunur" and d["en_iyi_validation"]["terfi"] is False
