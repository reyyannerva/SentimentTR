"""Önbelleğe alınmış paylaşılan kaynaklar (model, veritabanı bağlantısı, rapor verileri)."""

from __future__ import annotations

import streamlit as st

from sentimenttr.app import services


@st.cache_resource(show_spinner="Model yükleniyor ve doğrulanıyor…")
def model_diagnostics() -> services.ModelDiagnostics:
    return services.load_active_model()


@st.cache_resource(show_spinner="Deneysel yıldız modeli yükleniyor ve doğrulanıyor…")
def star_model():
    return services.load_star_model()


@st.cache_resource(show_spinner=False)
def database():
    return services.connect_readonly()


@st.cache_data(show_spinner=False)
def overview_data() -> dict:
    return services.dataset_overview(database())


@st.cache_data(show_spinner=False)
def product_table(min_reviews: int):
    return services.product_table(database(), min_reviews)


@st.cache_data(show_spinner=False)
def product_ratings(products: tuple[str, ...]):
    return services.product_ratings(database(), list(products))


@st.cache_data(show_spinner=False)
def report_json(name: str):
    return services.read_json(name)


@st.cache_data(show_spinner=False)
def report_csv(name: str):
    return services.read_csv(name)


def active_model():
    return model_diagnostics().active


@st.cache_data(show_spinner=False)
def evidence_json(name: str):
    return services.read_evidence_json(name)


@st.cache_data(show_spinner=False)
def evidence_csv(name: str):
    return services.read_evidence_csv(name)


@st.cache_data(show_spinner=False)
def experiment_inventory():
    return services.experiment_inventory()


@st.cache_data(show_spinner=False, ttl=60)
def acceptance_record():
    return services.acceptance_record()
