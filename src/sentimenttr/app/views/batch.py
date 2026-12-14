"""Sayfa 3 — Toplu Yorum Analizi."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sentimenttr import config
from sentimenttr.app import charts, services, state, ui
from sentimenttr.evaluation import CLASS_ORDER

DEMO_CSV = config.PROJECT_ROOT / "examples" / "demo_yorumlari.csv"
RATING_HINTS = ("puan", "yildiz", "yıldız", "rating", "star", "score")
NO_RATING = "(yıldız sütunu yok)"


def _guess_rating(columns: list[str], text_column: str) -> int:
    for i, c in enumerate(columns):
        if c != text_column and any(h in str(c).casefold() for h in RATING_HINTS):
            return i + 1
    return 0


def _reset() -> None:
    """Yüklenen dosyayı ve sonuçları oturumdan temizler (yükleyici yeni bir anahtarla sıfırlanır)."""
    st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
    st.session_state.pop("batch_result", None)


def render() -> None:
    ui.page_header(
        "Toplu yorum analizi", "CSV dosyasındaki yorumları toplu sınıflandırın",
        f"En fazla {services.BATCH_MAX_BYTES // 2**20} MB ve {ui.fmt_int(services.BATCH_MAX_ROWS)} satırlık bir CSV yükleyin. "
        "Dosya yalnızca bu oturumun belleğinde işlenir; diske kaydedilmez.")
    active = state.active_model()
    if active is None:
        ui.note("Model yüklenemediği için toplu analiz yapılamıyor.", "error")
        return

    upload = st.file_uploader("CSV dosyası", type=["csv"], accept_multiple_files=False,
                              key=f"batch_upload_{st.session_state.get('upload_version', 0)}",
                              help="UTF-8, UTF-8 BOM veya Windows-1254 (Türkçe) kodlaması; virgül, noktalı virgül veya sekme "
                                   "ayırıcı. İlk satır sütun başlıkları olmalıdır.")
    if upload is None:
        st.session_state.pop("batch_result", None)
        ui.empty_state("Henüz dosya yüklenmedi",
                       "Yorum metinlerini içeren bir sütunu olan CSV dosyası yükleyin. Denemek için 30 sentetik yorumdan oluşan "
                       "örnek dosyayı indirebilirsiniz.")
        if DEMO_CSV.exists():
            st.download_button("Örnek CSV'yi indir (sentetik)", data=DEMO_CSV.read_bytes(), file_name="sentimenttr_ornek_yorumlar.csv",
                               mime="text/csv", icon=":material/download:")
        return
    try:
        frame, encoding = services.read_uploaded_csv(upload.getvalue())
    except services.BatchInputError as error:
        ui.note(str(error), "error")
        services.log_event("batch_rejected", reason=type(error).__name__)
        return

    st.markdown(f'<p class="str-muted">{ui.fmt_int(len(frame))} satır · {frame.shape[1]} sütun · kodlama: {encoding}</p>',
                unsafe_allow_html=True)
    columns = list(frame.columns)
    column = st.selectbox("Yorum metnini içeren sütun", columns, index=services.guess_text_column(frame))
    rating_options = [NO_RATING] + [c for c in columns if c != column]
    rating_choice = st.selectbox("İsteğe bağlı: gerçek yıldız puanı sütunu (1–5)", rating_options,
                                 index=min(_guess_rating(columns, column), len(rating_options) - 1),
                                 help="Seçilirse model tahmini, yıldızdan türetilen sınıfla (1–2★ Olumsuz, 3★ Nötr, 4–5★ Olumlu) "
                                      "karşılaştırılır. Yıldız modele girdi olarak verilmez.")
    rating_column = None if rating_choice == NO_RATING else rating_choice
    empty = int(frame[column].astype(str).str.strip().eq("").sum())
    if empty:
        ui.note(f"{ui.fmt_int(empty)} satırda yorum boş; bu satırlar 'Geçersiz' olarak işaretlenecek.", "warn")
    estimate = len(frame) / 35 if active.kind == "transformer" else len(frame) / 500
    st.caption(f"Tahmini süre: yaklaşık {max(1, round(estimate))} sn (CPU).")

    signature = (upload.name, upload.size, column, rating_column)
    run_col, reset_col = st.columns([1, 4])
    reset_col.button("Yeni analiz", on_click=_reset, icon=":material/restart_alt:",
                     help="Yüklenen dosyayı ve sonuçları bu oturumdan temizler.")
    if run_col.button("Toplu analizi başlat", type="primary", icon=":material/play_arrow:"):
        texts = frame[column].astype(str).tolist()
        results: list[dict] = []
        progress = st.progress(0.0, text="Analiz ediliyor…")
        total_seconds = 0.0
        for start in range(0, len(texts), services.BATCH_CHUNK):
            chunk, seconds = services.predict(active, texts[start:start + services.BATCH_CHUNK])
            results.extend(chunk)
            total_seconds += seconds
            done = min(len(texts), start + services.BATCH_CHUNK)
            progress.progress(done / len(texts), text=f"{ui.fmt_int(done)} / {ui.fmt_int(len(texts))} yorum")
        progress.empty()
        st.session_state["batch_result"] = {
            "signature": signature, "seconds": total_seconds,
            "frame": services.results_frame(frame, column, results, active.provides_probabilities,
                                            services.confidence_column(active), rating_column)}

    stored = st.session_state.get("batch_result")
    if not stored or stored["signature"] != signature:
        return
    result: pd.DataFrame = stored["frame"]
    conf_col = services.confidence_column(active)
    valid = result[result["Tahmin"].ne("Geçersiz")]
    ui.section("Özet")
    c1, c2, c3, c4 = st.columns(4)
    invalid = int(result["Girdi durumu"].eq("Geçersiz").sum())
    unsupported = int(result["Girdi durumu"].eq("Desteklenmeyen").sum())
    with c1:
        ui.kpi("Analiz edilen yorum", ui.fmt_int(len(valid)),
               f"Toplam {ui.fmt_int(len(result))} satır · geçersiz {ui.fmt_int(invalid)} · desteklenmeyen "
               f"{ui.fmt_int(unsupported)} (atlanmadı, işaretlendi)", tone="accent")
    with c2:
        ui.kpi("Olumsuz payı", ui.fmt_pct((valid["Tahmin"] == "Olumsuz").mean() if len(valid) else 0),
               "Analiz edilen yorumlar içinde · model tahmini", tone="neg")
    with c3:
        ui.kpi("Düşük güvenli tahmin", ui.fmt_int((valid["Güven düzeyi"] == "Düşük").sum()), "İnsan incelemesi önerilir", tone="neu")
    with c4:
        rate = len(result) / max(stored["seconds"], 1e-6)
        ui.kpi("Toplam süre", ui.fmt_seconds(stored["seconds"]), f"{ui.fmt_int(rate)} satır/sn · yerel CPU")
    duplicates = int(result["Dosyada tekrar"].sum())
    warned = int(result["Girdi durumu"].eq("Uyarılı").sum())
    extra = [f"Dosya içinde metni yinelenen satır: {ui.fmt_int(duplicates)} (sayımlardan çıkarılmadı)",
             f"Uyarılı girdi (ör. yalnızca emoji): {ui.fmt_int(warned)}"]
    if "Puan–metin" in result:
        compared = result["Puan–metin"].ne("")
        mismatch = result["Puan–metin"].isin(["Uyumsuz", "Ters yön"])
        opposite = result["Puan–metin"].eq("Ters yön")
        extra.append(f"Puan–metin uyumsuzluğu: {ui.fmt_int(mismatch.sum())} / {ui.fmt_int(compared.sum())} "
                     f"karşılaştırılabilir satır (ters yön: {ui.fmt_int(opposite.sum())})")
    st.markdown("".join(ui.chip(t) for t in extra), unsafe_allow_html=True)

    if len(valid):
        dist = valid["Tahmin"].value_counts().reindex(CLASS_ORDER, fill_value=0).rename_axis("sinif").reset_index(name="yorum")
        st.altair_chart(charts.sentiment_bars(dist, "sinif", "yorum", "Yorum sayısı (model tahmini)"), width="stretch")

    ui.section("Sonuçlar")
    f1, f2, f3 = st.columns(3)
    labels = f1.multiselect("Tahmin", list(CLASS_ORDER) + ["Geçersiz"], default=list(CLASS_ORDER) + ["Geçersiz"])
    levels = f2.multiselect("Güven düzeyi", ["Yüksek", "Orta", "Düşük"], default=["Yüksek", "Orta", "Düşük"])
    statuses = f3.multiselect("Girdi durumu", list(services.STATUS_TR.values()), default=list(services.STATUS_TR.values()))
    g1, g2, g3 = st.columns(3)
    query = g1.text_input("Metinde ara", placeholder="ör. kargo")
    only_dup = g2.checkbox("Yalnızca dosyada yinelenenler")
    only_mismatch = g3.checkbox("Yalnızca puan–metin uyumsuz olanlar", disabled="Puan–metin" not in result,
                                help="Etkinleştirmek için yıldız puanı sütunu seçin.")
    mask = (result["Tahmin"].isin(labels) & (result["Güven düzeyi"].isin(levels) | result["Tahmin"].eq("Geçersiz"))
            & result["Girdi durumu"].isin(statuses))
    if query.strip():
        mask &= result[stored_text_column(result, stored)].astype(str).str.contains(query.strip(), case=False, regex=False)
    if only_dup:
        mask &= result["Dosyada tekrar"]
    if only_mismatch and "Puan–metin" in result:
        mask &= result["Puan–metin"].isin(["Uyumsuz", "Ters yön"])
    shown = result[mask]
    explanation = ("kalibre edilmiş güven, en olası sınıfın sıcaklık ölçeklemesiyle kalibre edilmiş olasılığıdır"
                   if active.calibration else "tahmini güvenilirlik, tahminin doğru olma olasılığının tahminidir")
    st.caption(f"{ui.fmt_int(len(shown))} / {ui.fmt_int(len(result))} satır gösteriliyor. Yüzdeler yorum düzeyindedir "
               f"(müşteri düzeyinde değildir); {explanation}.")
    percent_cols = {c: st.column_config.NumberColumn(format="percent") for c in result.columns
                    if c in (conf_col, "Belirsizlik (entropi)") or c.startswith("Olasılık ")}
    st.dataframe(shown, hide_index=True, width="stretch", height=360, column_config=percent_cols)
    st.download_button("Tüm sonuçları CSV olarak indir", data=services.safe_csv_bytes(result),
                       file_name="sentimenttr_toplu_sonuclar.csv", mime="text/csv", icon=":material/download:")


def stored_text_column(result: pd.DataFrame, stored: dict) -> str:
    """Saklanan imzadan metin sütununu döndürür."""
    return stored["signature"][2]
