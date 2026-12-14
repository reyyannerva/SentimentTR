"""SentimentTR Streamlit giriş noktası.

Çalıştırma:  .venv\\Scripts\\python.exe -m streamlit run src\\sentimenttr\\app\\main.py
(veya proje kökündeki start_sentimenttr.bat)
"""

from __future__ import annotations

from sentimenttr import storage_boot

storage_boot.apply()

import streamlit as st  # noqa: E402

from sentimenttr.app import state, ui  # noqa: E402
from sentimenttr.app.views import analyze, batch, lab, overview, products, system  # noqa: E402

st.set_page_config(page_title="SentimentTR — Türkçe Duygu Analitiği", layout="wide", initial_sidebar_state="auto")
ui.apply_theme()
ui.sidebar_brand()

pages = [
    st.Page(overview.render, title="Genel Bakış", icon=":material/dashboard:", url_path="genel-bakis", default=True),
    st.Page(analyze.render, title="Akıllı Yorum Analizi", icon=":material/rate_review:", url_path="yorum-analizi"),
    st.Page(batch.render, title="Toplu Yorum Analizi", icon=":material/upload_file:", url_path="toplu-analiz"),
    st.Page(products.render, title="Ürün Analitiği", icon=":material/inventory_2:", url_path="urun-analitigi"),
    st.Page(lab.render, title="Model Laboratuvarı", icon=":material/science:", url_path="model-laboratuvari"),
    st.Page(system.render, title="Sistem ve Güvenilirlik", icon=":material/verified_user:", url_path="sistem"),
]
ui.PAGES.update(dict(zip(["overview", "analyze", "batch", "products", "lab", "system"], pages)))
navigation = st.navigation(pages, position="sidebar")

diagnostics = state.model_diagnostics()
with st.sidebar:
    st.divider()
    if diagnostics.active:
        st.markdown(ui.status("Model hazır · yerel CPU · çevrimdışı"), unsafe_allow_html=True)
        st.caption(f"Etkin model: **{diagnostics.active.model_id}**")
    else:
        st.markdown(ui.status("Model yüklenemedi", online=False), unsafe_allow_html=True)
        st.caption("Ayrıntılar için Sistem ve Güvenilirlik sayfasına bakın.")
    st.caption("Yerel prototip · veriler bu bilgisayardan çıkmaz")

navigation.run()
