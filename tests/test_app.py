"""SentimentTR Streamlit uygulaması: servis birim testleri ve AppTest duman testleri."""

import io

import pandas as pd
import pytest

from sentimenttr import config
from sentimenttr.app import services

MAIN = str(config.PROJECT_ROOT / "src" / "sentimenttr" / "app" / "main.py")


def test_csv_reader_handles_encodings_delimiters_and_limits():
    text = "id;Yorum Metni\n1;Çok güzel ürün\n2;\n"
    frame, enc = services.read_uploaded_csv(text.encode("cp1254"))
    assert enc in ("cp1254", "iso-8859-9") and list(frame.columns) == ["id", "Yorum Metni"]
    assert frame["Yorum Metni"].tolist() == ["Çok güzel ürün", ""]
    assert services.guess_text_column(frame) == 1
    frame, enc = services.read_uploaded_csv("a,b\n1,şık\n".encode("utf-8-sig"))
    assert enc == "utf-8-sig" and frame.loc[0, "b"] == "şık"
    with pytest.raises(services.BatchInputError, match="boş"):
        services.read_uploaded_csv(b"   ")
    with pytest.raises(services.BatchInputError, match="MB"):
        services.read_uploaded_csv(b"x" * (services.BATCH_MAX_BYTES + 1))
    many = "yorum\n" + "\n".join(f"metin {i}" for i in range(services.BATCH_MAX_ROWS + 5))
    with pytest.raises(services.BatchInputError, match="sınırını"):
        services.read_uploaded_csv(many.encode("utf-8"))


def test_results_frame_marks_invalid_rows_without_inventing_probabilities():
    results = [
        {"valid": True, "label": "Olumlu", "confidence_level": "Yüksek", "estimated_reliability": 0.97,
         "decision_scores": {"Olumsuz": 0.01, "Nötr": 0.02, "Olumlu": 0.97}, "message": ""},
        {"valid": False, "label": None, "confidence_level": None, "estimated_reliability": None,
         "decision_scores": None, "message": "Metin boş veya yalnızca boşluk içeriyor."},
    ]
    source = pd.DataFrame({"yorum": ["iyi", ""]})
    out = services.results_frame(source, "yorum", results, probabilities=False)
    assert out["Tahmin"].tolist() == ["Olumlu", "Geçersiz"]
    assert not any(c.startswith("Olasılık") for c in out.columns)
    assert "boş" in out.loc[1, "Not"]
    with_p = services.results_frame(source, "yorum", results, probabilities=True)
    assert with_p.loc[0, "Olasılık Olumlu"] == 0.97


def test_log_event_never_writes_long_text(tmp_path, monkeypatch):
    monkeypatch.setattr(services, "LOG_PATH", tmp_path / "app.log")
    services.get_logger().handlers.clear()
    services.log_event("predict", n=1, secret="x" * 200, model_id="G092-T02")
    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "G092-T02" in content and "x" * 100 not in content
    services.get_logger().handlers.clear()


def test_readonly_database_queries_are_parameterized():
    if not config.DB_PATH.exists():
        pytest.skip("Yerel veritabanı yok.")
    connection = services.connect_readonly()
    overview = services.dataset_overview(connection)
    assert overview["reviews"] == 106304 and overview["products"] == 735
    table = services.product_table(connection, 500)
    assert (table["yorum"] >= 500).all()
    evil = "x') OR 1=1 --"
    assert services.product_ratings(connection, [evil]).empty
    with pytest.raises(Exception):
        connection.execute("CREATE TABLE t (a INT)")


PAGE_SCRIPT = """
from sentimenttr.app import ui
from sentimenttr.app.views import {module}
ui.apply_theme()
{module}.render()
"""

needs_local = pytest.mark.skipif(not config.DB_PATH.exists(), reason="Yerel veri/artefakt yok.")


@needs_local
def test_main_entry_renders_default_page():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(MAIN, default_timeout=240).run()
    assert not app.exception
    assert any("Müşteri yorumlarından" in m.value for m in app.markdown)


@needs_local
@pytest.mark.parametrize("module", ["overview", "analyze", "batch", "products", "lab", "system"])
def test_every_page_renders_without_exception(module):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(PAGE_SCRIPT.format(module=module), default_timeout=240).run()
    assert not app.exception, app.exception


@needs_local
def test_single_review_analysis_flow():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(PAGE_SCRIPT.format(module="analyze"), default_timeout=240).run()
    app.text_area(key="review_text").input("Kumaşı berbat, ilk yıkamada çekti. Kesinlikle tavsiye etmiyorum.")
    app.button[0].click().run()
    assert not app.exception
    html = " ".join(m.value for m in app.markdown)
    assert "Olumsuz" in html and "str-words" in html
    app.text_area(key="review_text").input("   ")
    app.button[0].click().run()
    assert any("yorum yazın" in m.value for m in app.markdown)


@needs_local
def test_experimental_star_prediction_is_opt_in_and_reports_disagreement():
    from streamlit.testing.v1 import AppTest

    from sentimenttr import star_model

    if not star_model.available():
        pytest.skip("Yerel G21-MT ağırlıkları yok.")
    app = AppTest.from_string(PAGE_SCRIPT.format(module="analyze"), default_timeout=240).run()
    app.text_area(key="review_text").input("Kumaşı berbat, ilk yıkamada çekti. Kesinlikle tavsiye etmiyorum.")
    app.button[0].click().run()
    assert not any("Deneysel 1–5 yıldız" in m.value for m in app.markdown)  # varsayılan kapalı
    app.checkbox(key="show_star_prediction").check()
    app.radio(key="review_star").set_value("5")
    app.button[0].click().run()
    assert not app.exception, app.exception
    text = " ".join(m.value for m in app.markdown) + " ".join(c.value for c in app.caption)
    assert "Deneysel 1–5 yıldız" in text and "kalibre edilmemiştir" in text
    assert "En olası yıldız" in [m.label for m in app.metric]
    assert "Verilen puan: 5★" in text


@needs_local
def test_batch_flow_with_demo_csv():
    from streamlit.testing.v1 import AppTest

    from sentimenttr.app.views import batch  # noqa: F401  (içe aktarma denetimi)

    demo = (config.PROJECT_ROOT / "examples" / "demo_yorumlari.csv").read_bytes()
    frame, _ = services.read_uploaded_csv(demo)
    assert frame.columns[services.guess_text_column(frame)] == "yorum"
    assert len(frame) == 30
    from sentimenttr.app.views.batch import _guess_rating

    columns = list(frame.columns)
    assert columns[_guess_rating(columns, "yorum") - 1] == "sentetik_puan"
    assert services.star_to_class(frame["sentetik_puan"].iloc[0]) == "Olumlu"
    assert services.star_to_class(frame["sentetik_puan"].iloc[23]) is None  # puansız satır uydurulmaz


def test_csv_reader_never_splits_single_column_on_spaces():
    frame, _ = services.read_uploaded_csv("yorum\nharika ürün, tavsiye ederim\nçok kötü kalite\n".encode("utf-8"))
    assert frame.shape == (2, 1)
    tabbed, _ = services.read_uploaded_csv("no\tyorum\n1\tgüzel ürün\n".encode("utf-8"))
    assert list(tabbed.columns) == ["no", "yorum"]


def test_csv_export_neutralizes_spreadsheet_formulas():
    frame = pd.DataFrame({"yorum": ["=HYPERLINK(\"x\")", "+90 iyi", "@SUM(A1)", "normal yorum"], "skor": [0.5, -1.0, 2.0, 3.0]})
    text = services.safe_csv_bytes(frame).decode("utf-8-sig").splitlines()
    assert text[1].startswith("\"'=HYPERLINK") or text[1].startswith("'=HYPERLINK")
    assert text[2].startswith("'+90") and text[3].startswith("'@SUM")
    assert text[4].startswith("normal yorum") and text[2].endswith("-1.0")  # sayısal sütunlar değişmez


def test_input_warnings_flag_short_and_mixed_reviews():
    from sentimenttr.app.views.analyze import input_warnings

    assert input_warnings("Güzel")
    assert any("zıtlık" in w for w in input_warnings("Rengi çok güzel ama kalıbı dar geldi"))
    assert input_warnings("Kumaşı çok kaliteli, kargo hızlıydı, tavsiye ederim") == []


def test_input_capped_prediction_is_not_described_as_class_indecision():
    """G48 regresyonu: yalnız emoji gibi girdi uyarısıyla sınırlanan tahminlerde yüksek ham olasılık 'kalibre güven'
    olarak sunulmaz ve gerekçe sınıf kararsızlığı olarak anlatılmaz."""
    from sentimenttr.app.views.analyze import confidence_metric_label, interpretation_text

    capped = interpretation_text("Olumlu", "Düşük", input_capped=True)
    assert "girdi türü" in capped and "kararsız" not in capped
    assert "kararsız" in interpretation_text("Nötr", "Düşük", input_capped=False)
    assert interpretation_text("Olumlu", "Yüksek", input_capped=False).startswith("Yorum genel olarak")
    assert "güvenilmez" in confidence_metric_label(True, True)
    assert confidence_metric_label(True, False) == "Kalibre edilmiş güven"
    assert confidence_metric_label(False, False) == "Tahmini güvenilirlik"


def test_user_text_is_html_escaped_in_word_highlights_and_notes():
    """G51 güvenlik regresyonu: kullanıcı metninden gelen kelimeler ham HTML olarak işlenmez."""
    from sentimenttr.app import ui

    out = ui.word_highlights([{"word": "<script>alert(1)</script>", "importance": 0.5},
                              {"word": "<img src=x onerror=alert(1)>", "importance": -0.2}], "Olumlu")
    assert "<script>" not in out and "<img" not in out
    assert "&lt;script&gt;" in out and "&lt;img" in out
