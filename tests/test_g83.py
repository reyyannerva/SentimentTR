"""G83 — nihai web entegrasyonu regresyon testleri (araştırma entegrasyonu, eksik artefakt, eski iddialar)."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from sentimenttr import config
from sentimenttr.app import services

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ROOT / "src" / "sentimenttr" / "app" / "views"
PAGE = """
from sentimenttr.app import ui
from sentimenttr.app.views import {module}
ui.apply_theme()
{module}.render()
"""
needs_local = pytest.mark.skipif(not config.DB_PATH.exists(), reason="Yerel veri/artefakt yok.")


def _markdown(app) -> str:
    return " ".join(m.value for m in app.markdown)


def test_inventory_counts_real_experiments_and_keeps_eval_sets_apart():
    inv = services.experiment_inventory()
    assert inv is not None
    real = inv[inv["sayılır"]]
    raw = pd.read_csv(services.EVIDENCE_DIR / "tum_deneyler_envanteri.csv")
    assert len(real) == int(raw["sayılır"].astype(str).str.lower().eq("true").sum())
    summary = services.family_summary(inv)
    assert summary["Gerçek deney"].sum() == len(real)
    # her ailenin en iyi değeri, ölçüldüğü kümeyle birlikte raporlanır
    assert summary["Ölçüldüğü küme"].ne("").all()
    g82 = summary[summary["Yöntem ailesi"].str.contains("damıtma")]
    assert len(g82) == 1 and g82["Gerçek deney"].iloc[0] == 8


def test_inventory_missing_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(services, "EVIDENCE_DIR", tmp_path)
    assert services.experiment_inventory() is None
    assert services.read_evidence_json("g81_insan_dogrulamasi.json") is None


def test_hash_verification_reports_missing_files_instead_of_failing(tmp_path, monkeypatch):
    record = {"dosyalar": [{"dosya": "yok/olmayan_model.safetensors", "sha256": "0" * 64},
                           {"dosya": "README.md", "sha256": "1" * 64}]}
    (tmp_path / "g80_korunan_hashler.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(services, "EVIDENCE_DIR", tmp_path)
    out = services.verify_protected_hashes()
    status = {r["Dosya"]: r["Durum"] for r in out["rows"]}
    assert status["yok/olmayan_model.safetensors"] == "eksik"
    assert status["README.md"] == "UYUŞMUYOR"
    assert out["missing"] == 1 and out["matched"] == 0


def test_missing_final_model_message_guides_new_clone(monkeypatch):
    import sentimenttr.final_selection as fs

    def boom(_registry):
        raise FileNotFoundError("artifacts/models/g092/T02/model/model.safetensors")

    monkeypatch.setattr(fs, "verify_frozen_artifacts", boom)
    diag = services.load_active_model()
    text = " ".join(m for _, m in diag.messages)
    assert "Nihai model bulunamadı" in text and "Git deposunda bulunmaz" in text


def test_no_stale_or_overclaimed_statements_in_app_sources():
    src = "\n".join(p.read_text(encoding="utf-8") for p in VIEWS.glob("*.py"))
    assert not re.search(r"\b213\b", src), "sabit yazılmış eski deney sayısı"
    assert "insan tarafından doğrulanmamıştır" not in src
    assert "MIT lisansı)" not in src  # lisans doğrulanmadı; kesin bilgi gibi sunulmaz
    assert "üst sınır değil" in src  # plato kanıtlanmış sınır olarak sunulmaz
    assert "kör insan etiketlemesi değil" in src


def test_demo_examples_include_hard_and_invalid_cases():
    from sentimenttr.app.views.analyze import EXAMPLES

    names = " ".join(EXAMPLES)
    assert "Zor örnek: ironi" in names and "Girdi denetimi" in names


@needs_local
def test_lab_renders_research_map_human_validation_and_g82():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(PAGE.format(module="lab"), default_timeout=300).run()
    assert not app.exception
    labels = [t.label for t in app.tabs]
    for expected in ("Araştırma haritası ve envanter", "İnsan doğrulaması (G81)", "Araştırma (G37–G82)", "Nihai seçim"):
        assert expected in labels
    md = _markdown(app)
    assert "yapay zekâ danışmanlı, tek değerlendiricili" in md
    tables = " ".join(df.value.to_string() for df in app.dataframe)
    assert "örneklem-içi" in tables
    assert "G82 · Bilgi damıtma" in md
    assert "Neden hâlâ T02" in md or "neden hâlâ T02" in md


@needs_local
def test_overview_shows_test_metrics_from_evaluation_file():
    from streamlit.testing.v1 import AppTest

    test = json.loads((config.METRICS_DIR / "final_test_evaluation.json").read_text(encoding="utf-8"))["final_model"]
    app = AppTest.from_string(PAGE.format(module="overview"), default_timeout=300).run()
    assert not app.exception
    md = _markdown(app)
    for key in ("weighted_f1", "balanced_accuracy", "macro_f1"):
        assert f"{test[key]:.3f}".replace(".", ",") in md
    inv = services.experiment_inventory()
    assert f">{int(inv['sayılır'].sum())}<" in md  # deney sayısı envanterden canlı


@needs_local
def test_system_page_hash_button_verifies_protected_artifacts():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(PAGE.format(module="system"), default_timeout=300).run()
    assert not app.exception
    app.button[0].click().run()
    assert "dosya kayıtlı özetle eşleşiyor" in _markdown(app)
