"""Sayfa 2 — Akıllı Yorum Analizi."""

from __future__ import annotations

import re

import streamlit as st

from sentimenttr.app import charts, services, state, ui

EXAMPLES = {
    "Örnek seçin…": "",
    "Açıkça olumlu": "Ürün tam beklediğim gibi geldi, kumaşı kaliteli ve dikişleri çok düzgün. Kesinlikle tavsiye ederim.",
    "Açıkça olumsuz": "İlk yıkamada rengi attı ve çekti. Müşteri hizmetlerine ulaşamadım, param çöpe gitti.",
    "Karışık (olumlu + olumsuz)": "Rengi ve modeli çok güzel ama kalıbı dar, bir beden büyük alınmalı. Kargo da geç geldi.",
    "Çekinceli / nötr": "Fiyatına göre idare eder, çok kaliteli değil ama iş görür.",
    "Gayriresmî yazım": "cok guzel urun bayildim kizim da cok sevdi tesekkurler",
    "Emoji ve tekrar": "Süperrr 😍😍 hızlı kargo, paketleme özenli 👍",
    "Belirsiz (bağlamsız)": "Annem için aldım.",
    "Olumsuzluk ifadesi": "Hiç fena değil, beklediğimden iyi çıktı.",
    "Karışık: ürün iyi, kargo kötü": "Ürün güzel ama kargo çok geç geldi ve kutu ezilmişti.",
    "Çekinceli: beden sorunu": "Kalitesi iyi ama bir beden küçük geldi, değiştireceğim.",
    "Zor örnek: ironi": "Harika bir ürün, iki gün kullandım ve bozuldu. Tebrikler gerçekten!",
    "Zor örnek: ortalama değerlendirme": "Ürün fiyatına göre normal, beklentimi ne karşıladı ne de hayal kırıklığı yarattı.",
    "Girdi denetimi: anlamsız metin": "asdfgh qwerty zxcv",
}

INTERPRETATION = {
    "Olumlu": "Yorum genel olarak memnuniyet bildiriyor.",
    "Olumsuz": "Yorum memnuniyetsizlik veya şikâyet içeriyor; müşteri deneyimi açısından takip edilmesi gereken bir sinyal.",
    "Nötr": "Yorum karışık ya da çekinceli bir değerlendirme içeriyor; eğitim verisindeki 3 yıldızlı yorumlara benziyor.",
}


CONTRAST = re.compile(r"\b(ama|fakat|ancak|lakin|yalnız|ne var ki|buna rağmen|rağmen)\b", re.IGNORECASE)


def interpretation_text(label: str, confidence_level: str, input_capped: bool) -> str:
    """Sonuç yorumu. Güven düzeyi girdi kalitesi uyarısıyla sınırlandıysa (ör. yalnız emoji) gerekçe sınıf kararsızlığı
    değil girdi türüdür; metin bunu açıkça söyler (G48: yüksek olasılık ile 'Düşük' güven arasındaki çelişkiyi giderir)."""
    if input_capped:
        return (f"Model {label} sınıfını öneriyor; ancak bu girdi türü eğitim verisinde nadir olduğundan modelin olasılığı "
                "güvenilir değildir (aşağıdaki uyarıya bakın). Bu sonuç kesin bir değerlendirme olarak yorumlanmamalıdır.")
    if confidence_level == "Düşük":
        return (f"Model en olası sınıf olarak {label} sınıfını öneriyor, ancak sınıflar arasında kararsız; "
                "bu sonuç kesin bir değerlendirme olarak yorumlanmamalıdır.")
    return INTERPRETATION[label]


def confidence_metric_label(calibrated: bool, input_capped: bool) -> str:
    """Güven göstergesinin etiketi; girdi uyarısıyla sınırlanan tahminlerde ham olasılık olduğu belirtilir."""
    if input_capped:
        return "Model olasılığı (girdi uyarısı nedeniyle güvenilmez)"
    return "Kalibre edilmiş güven" if calibrated else "Tahmini güvenilirlik"


def input_warnings(text: str) -> list[str]:
    """Tahminden bağımsız, metne dayalı uyarılar (model çıktısını değiştirmez)."""
    warnings = []
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    if len(words) <= 2:
        warnings.append("Yorum çok kısa ve bağlam içermiyor; tek kelimelik ya da iki kelimelik metinlerde tahmin "
                        "güvenilirliği düşebilir.")
    if CONTRAST.search(text):
        warnings.append("Yorum zıtlık bağlacı içeriyor (ör. 'ama'); hem olumlu hem olumsuz görüş barındırabilir. Model tek bir "
                        "genel duygu etiketi üretir; karışık görüşleri ayrı ayrı göstermez.")
    return warnings


def _pick_example() -> None:
    choice = st.session_state.get("example_choice")
    if choice and EXAMPLES.get(choice):
        st.session_state["review_text"] = EXAMPLES[choice]


def _render_star_prediction(text: str, label: str, given_star: str, result: dict, manifest: dict) -> None:
    """Deneysel yıldız tahmini: en olası yıldız, beklenen yıldız, verilen puan ve 3 sınıf tahminiyle uyum ayrı gösterilir."""
    ui.section("Deneysel 1–5 yıldız tahmini")
    model, reason = state.star_model()
    if model is None:
        ui.note(f"Deneysel yıldız modeli kullanılamıyor: {reason}", "warn")
        return
    stars = model.predict([text])[0]
    val = manifest["validation"]
    left, right = st.columns([1.05, 1])
    with left:
        c1, c2 = st.columns(2)
        c1.metric("En olası yıldız", f"{stars['most_likely_star']}★",
                  help="Yıldız başlığının en yüksek olasılıklı sınıfı.")
        c2.metric("Beklenen yıldız", ui.fmt_num(stars["expected_star"], 2),
                  help="Yıldız olasılıklarının ağırlıklı ortalaması; olasılıklar kalibre edilmemiştir.")
        facts = [f"Verilen puan: {given_star + '★' if given_star != 'Bilinmiyor' else 'bilinmiyor'}",
                 f"3 sınıf tahmini: {label}", f"Yıldız grubu: {stars['grouped_class']}"]
        st.markdown("".join(ui.chip(c) for c in facts), unsafe_allow_html=True)
        agreement = services.star_head_agreement(label, stars)
        if agreement == "Uyumlu":
            ui.note(f"Yıldız tahmini ({stars['most_likely_star']}★) 3 sınıf tahminiyle ({label}) aynı duygu grubunda.", "info")
        elif agreement:
            ui.note(f"Modeller ayrışıyor: yıldız başlığı {stars['most_likely_star']}★ ({stars['grouped_class']}) öneriyor, "
                    f"etkin 3 sınıf model ise {label} tahmin etti. Bu iki çıktı farklı modellerden gelir; ayrışma "
                    "belirsizlik işaretidir, inceleme önerilir.", "warn")
        if given_star != "Bilinmiyor":
            diff = stars["most_likely_star"] - int(given_star)
            st.caption(f"Tahmin edilen yıldız ile verilen puan farkı: {diff:+d}.")
        if result.get("input_status") == "warning" or result.get("message"):
            st.caption("Girdi uyarılı olduğu için yıldız tahmini de düşük güvenilirlikte değerlendirilmelidir.")
    with right:
        st.altair_chart(charts.star_probability_bars(stars["star_probabilities"]), width="stretch")
    f1 = val["per_star_f1"]
    st.markdown(
        f'<p class="str-scale">Deneysel özellik. Validation kümesinde (test değil) QWK {ui.fmt_num(val["qwk"], 3)}, '
        f'en olası yıldız MAE {ui.fmt_num(val["mae_most_likely"], 3)}, ±1 yıldız doğruluğu %{round(100 * val["adjacent_accuracy"])}. '
        f'Yıldız bazında F1: 1★ {ui.fmt_num(f1["1"], 2)} · 2★ {ui.fmt_num(f1["2"], 2)} · 3★ {ui.fmt_num(f1["3"], 2)} · '
        f'4★ {ui.fmt_num(f1["4"], 2)} · 5★ {ui.fmt_num(f1["5"], 2)}. 2★ ve 4★ tahminleri zayıftır; yıldız olasılıkları '
        'kalibre edilmemiştir. Yıldız, 3 sınıf tahmininden türetilmez.</p>', unsafe_allow_html=True)


def render() -> None:
    ui.page_header(
        "Akıllı yorum analizi", "Tek bir yorumu analiz edin",
        "Türkçe bir müşteri yorumu girin. Model duygu sınıfını, tahminin ne kadar güvenilir olduğunu ve kararı en çok "
        "etkileyen kelimeleri gösterir. Hazır örnekler sentetiktir; bazıları modelin bilinen zayıflıklarını (ironi, "
        "ortalama/Nötr değerlendirmeler) göstermek için bilerek seçilmiştir.")
    active = state.active_model()
    if active is None:
        ui.note("Model yüklenemediği için analiz yapılamıyor. 'Sistem ve Güvenilirlik' sayfasındaki tanılamaya bakın.", "error")
        return

    st.selectbox("Hazır örnekler", list(EXAMPLES), key="example_choice", on_change=_pick_example)
    text = st.text_area("Müşteri yorumu", key="review_text", height=130, max_chars=services.MAX_INPUT_CHARS,
                        placeholder="Örneğin: Kumaşı çok kaliteli, kargo hızlıydı. Teşekkürler.")
    star = st.radio("İsteğe bağlı: müşterinin verdiği yıldız", ["Bilinmiyor", "1", "2", "3", "4", "5"], horizontal=True,
                    key="review_star", help="Yıldız modele girdi olarak verilmez; yalnızca tahminle karşılaştırılır.")
    star_status = services.star_model_status()
    want_stars = False
    if star_status["available"]:
        want_stars = st.checkbox(
            "Deneysel: 1–5 yıldız tahmini de göster", key="show_star_prediction",
            help="Ayrı bir çok görevli BERTurk modelinin (G21-MT) yıldız başlığı. İlk kullanımda ikinci bir model yüklenir "
                 "(yaklaşık 0,45 GB bellek). Validation ölçütünü karşıladığı için deneysel olarak sunulur; üretim özelliği değildir.")
    go = st.button("Analiz et", type="primary", icon=":material/psychology:")
    if not go:
        st.markdown(f'<p class="str-muted">Etkin model: {active.display_name} ({active.model_id}) · en fazla '
                    f'{ui.fmt_int(services.MAX_INPUT_CHARS)} karakter</p>', unsafe_allow_html=True)
        return
    if not text or not text.strip():
        ui.note("Lütfen analiz edilecek bir yorum yazın.", "warn")
        return

    (result,), seconds = services.predict(active, [text])
    if not result["valid"]:
        ui.note(result["message"], "warn")
        return

    label = result["label"]
    reliability = result["estimated_reliability"]
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown(ui.sentiment_badge(label), unsafe_allow_html=True)
        input_capped = result.get("input_status") == "warning"
        interpretation = interpretation_text(label, result["confidence_level"], input_capped)
        st.markdown(f"<p style='margin-top:10px'>{interpretation}</p>", unsafe_allow_html=True)
        chips = [f"Güven düzeyi: {result['confidence_level']}", f"Çıkarım süresi: {ui.fmt_seconds(seconds)}",
                 f"Model: {active.model_id}"]
        st.markdown("".join(ui.chip(c) for c in chips), unsafe_allow_html=True)
        if reliability is not None:
            if active.calibration:
                st.metric(confidence_metric_label(True, input_capped), ui.fmt_pct(reliability, 0),
                          help="En olası sınıfın sıcaklık ölçeklemesiyle (T = "
                               f"{ui.fmt_num(active.calibration['temperature'], 3)}) kalibre edilmiş olasılığı. Kalibrasyon "
                               "eğitim içi geliştirme ayrımında yapıldı ve validation kümesinde seçildi; test kümesinde "
                               "değerlendirilmedi.")
            else:
                st.metric(confidence_metric_label(False, input_capped), ui.fmt_pct(reliability, 0),
                          help="Hafif modelin karar marjından izotonik eşlemeyle tahmin edilen doğruluk olasılığı.")
        accuracy = services.level_accuracy(active) or {}
        level = result["confidence_level"]
        if level in accuracy and accuracy[level].get("accuracy") is not None:
            hint = (f"Validation kümesinde '{level}' güvenli tahminlerin yaklaşık %{round(100 * accuracy[level]['accuracy'])}'"
                    "i doğruydu (bağımsız test değil).")
            if level == "Düşük" and input_capped:
                ui.note("Güven düzeyi girdi uyarısı nedeniyle 'Düşük' olarak sınırlandı; bu yorumun bir insan tarafından "
                        "incelenmesi önerilir.", "warn")
            elif level == "Düşük":
                ui.note("Model bu tahminden emin değil. " + hint + " Bu yorumun bir insan tarafından incelenmesi önerilir.", "warn")
            elif level == "Orta":
                ui.note("Orta güvenli tahmin. " + hint, "info")
        elif level == "Düşük":
            ui.note("Model bu tahminden emin değil; bu yorumun bir insan tarafından incelenmesi önerilir.", "warn")
        if result.get("normalized_entropy") is not None:
            st.caption(f"Belirsizlik (normalize entropi, 0 = kesin, 1 = sınıflar eşit): "
                       f"{ui.fmt_num(result['normalized_entropy'], 2)}")
        if star != "Bilinmiyor":
            verdict = services.rating_text_disagreement(label, star)
            expected = services.star_to_class(star)
            if verdict == "Uyumlu":
                ui.note(f"Tahmin, verilen {star}★ puanıyla uyumlu ({expected}).", "info")
            elif verdict == "Ters yön":
                ui.note(f"Puan–metin çelişkisi: {star}★ puan {expected} sınıfına karşılık gelir, metin ise {label} olarak "
                        "sınıflandırıldı. Yorum ya yanlış puanlanmış ya da model hatalı olabilir; inceleme önerilir.", "warn")
            else:
                ui.note(f"Puan–metin uyumsuzluğu: {star}★ puan {expected} sınıfına karşılık gelir, model {label} tahmin etti. "
                        "3★ çevresindeki karışıklık bu veri setinde yaygındır.", "warn")
        if result.get("message"):
            ui.note(result["message"], "warn")
        for warning in input_warnings(text):
            ui.note(warning, "warn")
    with right:
        if active.provides_probabilities:
            st.altair_chart(charts.probability_bars(
                result["decision_scores"],
                title="Kalibre edilmiş sınıf olasılığı" if active.calibration else "Model olasılığı (softmax, kalibre değil)"),
                width="stretch")
            caption = ("Sınıf olasılıkları sıcaklık ölçeklemesiyle kalibre edilmiştir (sınıf kararını değiştirmez). 0,6–0,8 "
                       "aralığında model validation kümesinde hâlâ bir miktar aşırı güvenlidir."
                       if active.calibration else
                       "Softmax olasılıkları kalibre edilmemiştir; kalibrasyon dosyası bu modelle eşleşmedi.")
            st.markdown(f'<p class="str-scale">{caption}</p>', unsafe_allow_html=True)
        else:
            st.markdown(f"**Karar marjı:** {ui.fmt_num(result['decision_margin'], 2)}  \n"
                        "Hafif model olasılık üretmez; marj, en yüksek iki sınıf skoru arasındaki farktır.")

    if want_stars:
        _render_star_prediction(text, label, star, result, star_status["manifest"])

    ui.section("Tahmini en çok etkileyen kelimeler")
    with st.spinner("Kelime etkileri hesaplanıyor…"):
        explanation = services.explain(active, text)
    if explanation is None:
        st.caption("Açıklama üretilemedi.")
        return
    if explanation["method"] == "occlusion":
        st.markdown(ui.word_highlights(explanation["words"], explanation["target"]), unsafe_allow_html=True)
        st.markdown('<p class="str-scale">Renk yoğunluğu, kelime metinden çıkarıldığında tahmin edilen sınıfın olasılığının ne '
                    'kadar düştüğünü gösterir (kelime çıkarma duyarlılığı). Gri tonlu kelimeler çıkarıldığında olasılık artar. '
                    'Bu bir duyarlılık ölçüsüdür, nedensel bir açıklama değildir.</p>', unsafe_allow_html=True)
    else:
        rows = explanation["contributions"]
        st.dataframe({"İfade": [r["feature"] for r in rows], "Katkı": [r["contribution"] for r in rows]}, hide_index=True)
        st.caption("Doğrusal modelin kelime bloğu katkıları (katsayı × TF-IDF); karakter n-gram katkıları gösterilmez.")
