"""Sayfa 6 — Sistem ve Güvenilirlik."""

from __future__ import annotations

import streamlit as st

from sentimenttr.app import services, state, ui


def render() -> None:
    ui.page_header(
        "Sistem ve güvenilirlik", "Mimari, veri güvenceleri ve sorumlu kullanım",
        "SentimentTR'nin veri hattı, modelleme protokolü, güvenilirlik ölçümleri ve bilinen sınırlamaları.")

    diagram = services.figure_path("sistem/sistem_mimarisi.png")
    if diagram:
        st.image(str(diagram), width="stretch", caption="SentimentTR uçtan uca mimarisi")

    a, b = st.columns(2)
    with a:
        ui.section("Veri mimarisi")
        st.markdown(
            "- **Bronze:** Kaynak CSV'nin değiştirilmemiş kopyası (110.180 kayıt; SHA-256 ile doğrulanır).\n"
            "- **Silver:** Türkçe ön işleme (Unicode normalizasyonu, Türkçe büyük/küçük harf, e-posta/URL/telefon maskeleme), "
            "3.876 tam tekrarın çıkarılması, çelişkili etiket bayrakları (106.304 kayıt).\n"
            "- **Gold:** Model girdisi görünümleri; yalnızca `clean_text` tahmin girdisidir.\n"
            "- SQLite bütünlük ve yabancı anahtar denetimleri, idempotent ETL.")
        ui.section("Veri sızıntısı güvenceleri")
        st.markdown(
            "- Aynı temizlenmiş metin (metin grubu) yalnızca tek bir bölümde yer alır: **StratifiedGroupKFold** tabanlı "
            "74.409 / 15.949 / 15.946 bölme.\n"
            "- Bölme ataması parmak iziyle (SHA-256) dondurulur ve her eğitim/değerlendirmede doğrulanır.\n"
            "- TF-IDF sözlükleri, ağırlıklar, ofsetler ve kalibratörler yalnızca eğitim verisinden öğrenilir.\n"
            "- BERTurk erken durdurması train içindeki grup-ayrık geliştirme ayrımıyla yapılır.\n"
            "- Test bölümü model seçimi dondurulduktan sonra yalnızca bir kez açıldı.")
    with b:
        ui.section("Model güvenilirliği")
        active_now = state.active_model()
        calibration = active_now.calibration if active_now else None
        if calibration:
            levels = calibration.get("validation_levels", {})
            def _acc(name: str) -> str:
                value = levels.get(name, {}).get("accuracy")
                return ui.fmt_pct(value, 1) if value is not None else "—"
            st.markdown(
                f"- **Kalibre edilmiş güven:** Logitler sıcaklık ölçeklemesiyle (T = {ui.fmt_num(calibration['temperature'], 3)}) "
                "kalibre edilir; güven, en olası sınıfın kalibre olasılığıdır. Sınıf kararı değişmez. Kalibrasyon eğitim içi "
                "geliştirme ayrımında fit edildi, validation kümesinde seçildi; **test kümesinde değerlendirilmedi**.\n"
                f"- **Güven düzeyleri** (eşikler {ui.fmt_num(calibration['thresholds']['high'], 2)} / "
                f"{ui.fmt_num(calibration['thresholds']['medium'], 2)}): validation doğruluğu Yüksek {_acc('Yüksek')}, "
                f"Orta {_acc('Orta')}, Düşük {_acc('Düşük')}.\n"
                "- Eski izotonik güvenilirlik, seyrek bölgede 0 değerine düşebiliyordu; bu nedenle kullanımdan kaldırıldı "
                "(G23).\n"
                "- Girdi kalitesi denetimi boş, harfsiz, aşırı uzun ve eğitim sözlüğüyle hiç örtüşmeyen metinleri modele "
                "göndermez. Bu sezgisel bir denetimdir; genel dağılım dışı (OOD) tespiti değildir.")
        else:
            st.markdown(
                "- Etkin model için kalibrasyon dosyası yok veya model özetiyle eşleşmedi; gösterilen değerler "
                "**tahmini güvenilirlik** (hafif modelde karar marjından izotonik eşleme) ya da kalibre edilmemiş olasılıktır.\n"
                "- Girdi kalitesi denetimi her iki model için de uygulanır; sezgiseldir, genel OOD tespiti değildir.")
        st.markdown("- Tam validation kümesinde CPU ve GPU tahminleri 15.949 yorumun 15.948'inde aynıdır (nihai model).")
        ui.section("Bilinen sınırlamalar")
        st.markdown(
            "- Etiketler yıldız puanından türetilmiş **zayıf etiketlerdir**. Model, \"yıldız sınıfı\" tahmin eder. "
            "Yalnız 60 kayıtlık, tek değerlendiricili ve yapay zekâ danışmanlı bir insan doğrulaması yapıldı (G81): "
            "yıldız etiketi insanla %73 uyuştu, 3★'da %25. Bu küçük örneklem tüm veri setine genellenemez.\n"
            "- **Nötr** sınıfı zordur (nihai model test F1 0,362); karışık ve çekinceli yorumlar sık karışır.\n"
            "- Veri tek bir platform ve sınırlı ürün yelpazesinden gelir; başka alanlara genelleme ölçülmedi.\n"
            "- Alay, ironi ve bağlama dayalı ifadeler hatalı sınıflanabilir.\n"
            "- 224 gerçek deneyde validation Macro-F1 ≈ 0,70'in anlamlı biçimde üstüne çıkılamadı. Bu gözlenen bir "
            "platodur; kanıtlanmış bir matematiksel üst sınır değildir.")

    ui.section("Sorumlu kullanım ve gizlilik")
    st.markdown(
        "- Sonuçlar karar destek amaçlıdır; tek bir müşteri hakkında otomatik işlem yapmak için kullanılmamalıdır.\n"
        "- Düşük güvenli tahminler insan incelemesine yönlendirilmelidir.\n"
        "- Uygulama tamamen yerelde çalışır; yorumlar dış bir servise gönderilmez, yüklenen dosyalar diske yazılmaz, "
        "günlüklere yorum metni yazılmaz. Streamlit kullanım istatistikleri kapatılmıştır.\n"
        "- Düzenli ifade maskelemesi kişisel verilerin tamamen anonimleştirildiğini garanti etmez.")

    ui.section("Deneysel yıldız modeli")
    star = services.star_model_status()
    manifest = star["manifest"]
    if manifest:
        v = manifest["validation"]
        st.markdown(
            f"- Model: {manifest['model_id']} (çok görevli BERTurk, yıldız başlığı), durum: **{manifest['status']}**\n"
            f"- Ağırlık özeti (SHA-256): `{manifest['model_sha256'][:16]}…`; yalnızca safetensors, özet eşleşmezse yüklenmez\n"
            f"- Değerlendirme: {manifest['evaluation_split']}; QWK {ui.fmt_num(v['qwk'], 3)}, MAE {ui.fmt_num(v['mae_most_likely'], 3)}\n"
            f"- Yerelde kullanılabilir: {'evet' if star['available'] else 'hayır (ağırlık dosyası yok)'}; "
            "yıldız olasılıkları kalibre edilmemiştir")
    else:
        st.caption("Deneysel yıldız modeli kaydı bulunmuyor.")

    ui.section("İnsan doğrulaması ve etiketleme araçları")
    st.markdown(
        "- **Yapılan doğrulama (G81):** A60 kuyruğunun 60/60 kaydı veri odaklı etiketleme aracıyla "
        "(`start_veri_odakli_etiketleme.bat`) etiketlendi. Arayüzde yıldız, özgün etiket ve model tahmini gizlendi. "
        "Değerlendirici bazı kayıtlarda ChatGPT'ye danıştığını beyan etti; bu nedenle çalışma **yapay zekâ danışmanlı, "
        "tek değerlendiricili doğrulamadır**, bağımsız veya kör insan etiketlemesi değildir. Sonuçlar: Model "
        "Laboratuvarı → İnsan doğrulaması.\n"
        "- İnsan etiketleri eğitim verisine eklenmedi; özgün etiketler değiştirilmedi.\n"
        "- Ayrı, eski bir kör inceleme aracı da vardır (`start_insan_inceleme.bat`, http://localhost:8502); test "
        "bölümündeki K1 kuyruğu isteğe bağlıdır ve etiketlenmedi.")

    ui.section("Kullanım kapsamı")
    st.markdown(
        "- SentimentTR, **yerel çalışan, üretim kalitesinde bir prototiptir**; sunucu yalnızca `localhost` adresine bağlanır ve "
        "dış ağa açılmaz.\n"
        "- Harici bir sunucuya dağıtılmamış, yük testi ve güvenlik sertifikasyonu yapılmamıştır; herhangi bir mevzuata "
        "uygunluk iddiası taşımaz.\n"
        "- Veri seti Trendyol'dan derlenmiş geçmiş yorumlardır (Kaggle). Kaggle sayfasında lisans MIT olarak belirtilmiştir; "
        "bu bilgi G40'tan sonra yeniden doğrulanmadı. Veri canlı şirket verisi değildir ve tarih, satış veya müşteri "
        "kimliği içermez.")

    _render_verification()

    ui.section("Çalışma zamanı tanılaması")
    diagnostics = state.model_diagnostics()
    for level, message in diagnostics.messages:
        ui.note(message, {"ok": "info", "warning": "warn", "error": "error"}[level])
    active = diagnostics.active
    if active:
        st.markdown(f"**Etkin model:** {active.display_name} (`{active.model_id}`) · yükleme {ui.fmt_seconds(active.load_seconds)}")
        st.markdown(f"- Güven düzeyi: {active.trust or 'belirtilmemiş'}")
        cal = active.calibration
        st.markdown("- Kalibrasyon: " + (f"{cal['method']} (T = {ui.fmt_num(cal['temperature'], 3)}), model özeti "
                                         f"`{cal['model_sha256'][:12]}…` ile eşleşti" if cal else "yok"))
        if active.evaluation_note:
            st.markdown(f"- Metrik kaynağı: {active.evaluation_note}")
        for line in active.notes:
            st.markdown(f"- {line}")
    st.dataframe({"Bileşen": list(services.runtime_versions()), "Sürüm": list(services.runtime_versions().values())},
                 hide_index=True)


def _render_verification() -> None:
    """Ölçülmüş doğrulama: kayıtlı kabul sonuçları (test sayısı, bütünlük, tarayıcı) + isteğe bağlı canlı hash denetimi."""
    ui.section("Doğrulama ve yeniden üretilebilirlik")
    record = state.acceptance_record()
    if record:
        tests, integrity = record.get("testler", {}), record.get("butunluk", {})
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            ui.kpi("Otomatik testler", f"{ui.fmt_int(tests.get('gecen', 0))} / {ui.fmt_int(tests.get('toplam', 0))}",
                   f"geçti · ölçüm: {record.get('tarih', '—')}", tone="pos" if tests.get("basarisiz", 1) == 0 else "neg")
        with c2:
            ui.kpi("Bütünlük denetimi", f"{integrity.get('gecen', 0)} / {integrity.get('toplam', 0)}",
                   "Veri, bölümleme, model paketi, korunan kod", tone="pos" if integrity.get("tamam") else "neg")
        with c3:
            h = record.get("hashler", {})
            ui.kpi("Korunan artefakt özeti", f"{h.get('eslesen', 0)} / {h.get('toplam', 0)}", "SHA-256, G80 kaydına göre",
                   tone="pos" if h.get("eslesen") == h.get("toplam") else "neg")
        with c4:
            b = record.get("tarayici", {})
            ui.kpi("Tarayıcı kabulü", f"{b.get('gecen', 0)} / {b.get('toplam', 0)}",
                   "Gerçek Chrome · masaüstü, tablet, mobil", tone="pos" if b.get("gecen") == b.get("toplam") else "neu")
        st.caption("Bu değerler `scripts/g83_kabul_kaydi.py` ile ölçülüp kaydedildi; sabit yazılmış değildir. Testler yeniden "
                   "çalıştırıldığında sayı değişebilir.")
    else:
        ui.note("Kayıtlı kabul sonucu bulunamadı (reports/final_evidence/uygulama/g83_kabul_kaydi.json).", "warn")
    with st.expander("Korunan artefakt özetlerini şimdi yeniden hesapla"):
        st.caption("Model ağırlıkları, ham ve işlenmiş veri, veritabanı ve dondurulmuş paketlerin SHA-256 özetleri G80 "
                   "kaydıyla karşılaştırılır (yalnız okuma; büyük dosyalar nedeniyle birkaç saniye sürebilir).")
        if st.button("Özetleri doğrula", icon=":material/fingerprint:"):
            with st.spinner("SHA-256 hesaplanıyor…"):
                result = services.verify_protected_hashes()
            if not result["available"]:
                ui.note("Korunan özet kaydı bulunamadı.", "warn")
            else:
                kind = "ok" if result["matched"] == result["total"] else ("warn" if result["missing"] else "error")
                msg = f"{result['matched']} / {result['total']} dosya kayıtlı özetle eşleşiyor."
                if result["missing"]:
                    msg += (f" {result['missing']} dosya bu bilgisayarda yok (ör. depodan yeni klonlanmış ortamda model "
                            "ağırlıkları ve ham veri Git'e dahil değildir; kurulum rehberine bakın).")
                ui.note(msg, kind)
                st.dataframe(result["rows"], hide_index=True, width="stretch")
