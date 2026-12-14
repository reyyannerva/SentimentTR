"""Sayfa 1 — Genel Bakış."""

from __future__ import annotations

import streamlit as st

from sentimenttr.app import charts, state, ui


def render() -> None:
    ui.page_header(
        "Genel bakış", "Müşteri yorumlarından ölçülebilir memnuniyet içgörüsü",
        "SentimentTR, Türkçe ürün yorumlarını otomatik olarak Olumsuz, Nötr ve Olumlu diye ayırır; şikâyetleri öne çıkarır, "
        "ürünleri karşılaştırır ve puanıyla çelişen yorumları işaretler. Tamamen şirket bilgisayarında çalışır; yorumlar "
        "dışarı gönderilmez. Bu sayfadaki tüm sayılar gerçek veri setinden ve kayıtlı model değerlendirmelerinden gelir.")

    a, b, c = st.columns(3)
    with a:
        ui.feature("Şikâyetleri hızla bulun", "Tek bir yorumu ya da yüzlerce yorumluk bir CSV dosyasını saniyeler içinde "
                   "sınıflandırın; düşük güvenli tahminler insan incelemesi için ayrıca işaretlenir.")
        ui.page_link("analyze", "Yorum analiz et", ":material/rate_review:")
    with b:
        ui.feature("Toplu analiz ve rapor", "CSV yükleyin; duygu dağılımını, puan–metin çelişkilerini ve sorunlu yorumları "
                   "görün, sonuçları Excel uyumlu CSV olarak indirin.")
        ui.page_link("batch", "CSV yükle", ":material/upload_file:")
    with c:
        ui.feature("Ürünleri karşılaştırın", "Ürünlerin puan ve duygu dağılımlarını yan yana görün; hangi üründe "
                   "memnuniyetsizliğin yoğunlaştığını belirleyin.")
        ui.page_link("products", "Ürünleri karşılaştır", ":material/inventory_2:")

    try:
        data = state.overview_data()
    except FileNotFoundError as error:
        ui.note(f"Veri seti istatistikleri gösterilemiyor: {error}", "warn")
        data = None

    if data:
        ui.section("Veri seti")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            ui.kpi("İşlenmiş yorum", ui.fmt_int(data["reviews"]), f"Ham kayıt: {ui.fmt_int(data['raw_reviews'])} · tam tekrarlar çıkarıldı")
        with c2:
            ui.kpi("Ürün", ui.fmt_int(data["products"]), "Trendyol ürün sayfaları")
        sentiment = data["sentiment"].set_index("sinif")["yorum"]
        share = sentiment / sentiment.sum()
        with c3:
            ui.kpi("4–5 yıldızlı yorumların oranı", ui.fmt_pct(share.get("Olumlu", 0)),
                   f"Yorum düzeyinde (müşteri düzeyinde değil) · 1–2★ oranı {ui.fmt_pct(share.get('Olumsuz', 0))}", tone="pos")
        with c4:
            ui.kpi("Ortalama puan", ui.fmt_num(data["avg_rating"], 2) + " ★", "Tüm işlenmiş yorumlar (1–5)")

        left, right = st.columns(2)
        with left:
            ui.section("Duygu dağılımı (yıldızdan türetilmiş etiket)")
            st.altair_chart(charts.sentiment_bars(data["sentiment"], "sinif", "yorum", "Yorum sayısı"), width="stretch")
        with right:
            ui.section("Yıldız puanı dağılımı")
            st.altair_chart(charts.star_bars(data["rating"]), width="stretch")
        ui.note("Veri seti yoğun biçimde dengesizdir: yorumların yaklaşık %90'ı olumludur. Bu nedenle başarı, sınıfları eşit "
                "ağırlıklandıran Macro-F1 ile ölçülür; yalnızca doğruluk (accuracy) yanıltıcı olur.")

    test = state.report_json("final_test_evaluation.json")
    registry = state.report_json("final_model_registry.json")
    active = state.active_model()
    if active is not None and registry and active.model_id != registry["selected_model_id"]:
        ui.section(f"Etkin model performansı — {active.model_id}")
        ui.note(f"Şu anda nihai BERTurk modeli değil, {active.display_name} ({active.model_id}) tahmin üretiyor. Aşağıdaki "
                "değerler bu modele aittir; nihai modelin metrikleri gösterilmez.", "warn")
        c1, c2 = st.columns(2)
        with c1:
            ui.kpi("Validation Macro-F1", ui.fmt_num(active.validation_macro_f1) if active.validation_macro_f1 else "—",
                   "Geliştirme/model seçimi kümesi")
        with c2:
            ui.kpi("Test Macro-F1", ui.fmt_num(active.test_macro_f1) if active.test_macro_f1 else "—",
                   active.evaluation_note or "")
        test = None
    if test and registry:
        f = test["final_model"]
        ui.section("Nihai model performansı — bağımsız test (15.946 yorum)")
        c1, c2, c3, c4 = st.columns(4)
        lo, hi = f["bootstrap_ci95"]["macro_f1"]
        with c1:
            ui.kpi("Macro-F1", ui.fmt_num(f["macro_f1"]), f"Ana ölçüt · %95 GA {ui.fmt_num(lo)}–{ui.fmt_num(hi)}", tone="accent")
        with c2:
            ui.kpi("Doğruluk (accuracy)", ui.fmt_pct(f["accuracy"]), "Dengesiz veride yanıltıcı olabilir")
        with c3:
            ui.kpi("Ağırlıklı F1", ui.fmt_num(f["weighted_f1"]), "Sınıf büyüklüğüyle ağırlıklı")
        with c4:
            ui.kpi("Dengeli doğruluk", ui.fmt_num(f["balanced_accuracy"]), "Sınıf duyarlılıklarının ortalaması")
        pc = f["per_class"]
        st.markdown(
            f'<p class="str-muted">Sınıf F1 (test): Olumsuz {ui.fmt_num(pc["Olumsuz"]["f1"])} · Nötr '
            f'{ui.fmt_num(pc["Nötr"]["f1"])} (en zor sınıf) · Olumlu {ui.fmt_num(pc["Olumlu"]["f1"])}. '
            f'Model: <b>{registry["display_name"]}</b> ({registry["selected_model_id"]}) · temel model '
            f'{registry["base_model"]["id"]} · test bölümü model seçimi dondurulduktan sonra yalnızca bir kez kullanıldı; '
            f'kalibrasyon sınıf kararını değiştirmez.</p>', unsafe_allow_html=True)

    _research_summary()

    ui.note("Sistem bir karar destek aracıdır. Açık olumlu ve olumsuz yorumlarda güçlüdür; Nötr, karışık ve ironik "
            "yorumlarda sık yanılır. Düşük güvenli tahminler insan incelemesine gönderilmelidir.")


def _research_summary() -> None:
    """Araştırma özeti: deney sayısı envanterden canlı sayılır; diğer değerler kayıtlı kanıt dosyalarından okunur."""
    inv = state.experiment_inventory()
    g80 = state.report_json("g71_g80_ozet.json")
    g81 = state.evidence_json("g81_insan_dogrulamasi.json")
    if inv is None or not g80:
        return
    ui.section("Araştırma özeti")
    best = g80["en_iyi_validation"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Gerçek deney", ui.fmt_int(inv["sayılır"].sum()), "Klasik ML, transformer, topluluk, damıtma…")
    with c2:
        ui.kpi("En iyi validation Macro-F1", ui.fmt_num(best["macro_f1"], 4),
               f"M9 (9 model) · T02'ye fark {best['vs_T02']['diff']:+.4f}, anlamlı değil".replace(".", ","))
    with c3:
        ui.kpi("Yayındaki model", "G092-T02", "Tek model · daha ucuz · terfi ölçütünü geçen aday yok", tone="pos")
    with c4:
        if g81:
            star = g81["karşılaştırmalar"]["yildiz_etiketi_vs_insan"]
            ui.kpi("İnsan doğrulaması (A60)", ui.fmt_pct(star["uyum"]),
                   f"Yıldız ↔ insan uyumu · κ {ui.fmt_num(star['cohen_kappa'], 2)} · 60 kayıt, tek değerlendirici, "
                   "YZ danışmanlı", tone="neu")
    ui.page_link("lab", "Araştırmanın ayrıntıları: Model laboratuvarı", ":material/science:")
