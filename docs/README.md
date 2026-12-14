# Belge dizini

## Temel belgeler (önce bunları okuyun)

| Konu | Belge |
|---|---|
| Veri kaynağı, lisans notu ve doğrulama | [veri_kaynagi_ve_dogrulama.md](veri_kaynagi_ve_dogrulama.md) |
| Veri sözlüğü | [veri_sozlugu.md](veri_sozlugu.md) |
| Veri mimarisi (Bronze–Silver–Gold) | [veri_mimarisi.md](veri_mimarisi.md) |
| Ön işleme | [on_isleme.md](on_isleme.md) |
| Veri ayrımı ve sızıntı önlemleri | [veri_ayrimi.md](veri_ayrimi.md) |
| Keşifsel veri analizi | [veri_analizi.md](veri_analizi.md) |
| Taban deneyler | [taban_deneyler.md](taban_deneyler.md) |
| Kelime ve karakter TF-IDF karşılaştırması (vize sorusu) | [k2_kelime_karakter.md](k2_kelime_karakter.md) |
| Model seçimi | [model_secimi.md](model_secimi.md) |
| Bağımsız test | [final_test.md](final_test.md) |
| Hata analizi | [hata_analizi.md](hata_analizi.md) |
| BERTurk eğitimi (Colab) | [transformer_colab.md](transformer_colab.md) |
| Model dosyaları: edinme, doğrulama, teslim | [model_dosyalari.md](model_dosyalari.md) |
| Uygulama | [uygulama.md](uygulama.md) |
| Canlı demo kılavuzu | [g83_canli_demo_kilavuzu.md](g83_canli_demo_kilavuzu.md) |
| Deney protokolü | [g17_deney_protokolu.md](g17_deney_protokolu.md) |
| Literatür incelemesi | [literatur_incelemesi.md](literatur_incelemesi.md) |

## Geliştirme kaydı (aşama raporları)

Aşağıdaki belgeler projenin aşama aşama gelişimini ve her aşamanın kanıtlarını kaydeder. Bazıları sonraki aşamalarda
güncellenmiştir. Güncel sonuçlar için yukarıdaki belgeleri ve
[final kanıt dizinini](../reports/final_evidence/README.md) esas alın.

| Aşama | Belgeler |
|---|---|
| G00–G16 (plan ve temel hat) | [g00_uygulama_plani.md](g00_uygulama_plani.md) |
| G17–G29 (iyileştirme ve ürünleşme) | [g17_g29_sonuc_raporu.md](g17_g29_sonuc_raporu.md), [g19_g28_iyilestirmeler.md](g19_g28_iyilestirmeler.md), [g24_saglamlik.md](g24_saglamlik.md), [gelismis_modeller.md](gelismis_modeller.md), [model_optimizasyonu.md](model_optimizasyonu.md), [insan_inceleme_yonergesi.md](insan_inceleme_yonergesi.md) |
| G30–G37 (GPU araştırma çerçevesi) | [g30_g36_sonuc_raporu.md](g30_g36_sonuc_raporu.md), [g32_kok_neden_analizi.md](g32_kok_neden_analizi.md), [g33_deney_protokolu.md](g33_deney_protokolu.md), [g34_deney_envanteri.md](g34_deney_envanteri.md), [r7_m6_celiskili_kayitlar.md](r7_m6_celiskili_kayitlar.md), [colab_calistirma_kilavuzu.md](colab_calistirma_kilavuzu.md), [g37_sonuc_raporu.md](g37_sonuc_raporu.md), [g37_deney_envanteri.md](g37_deney_envanteri.md), [g37_dogrulama_raporu.md](g37_dogrulama_raporu.md), [g37_model_secim_protokolu.md](g37_model_secim_protokolu.md), [g37_literatur_arastirmasi.md](g37_literatur_arastirmasi.md), [g37_colab_kilavuzu.md](g37_colab_kilavuzu.md) |
| G38–G57 (eğitim kök neden analizi ve transfer öğrenme) | [g56_egitim_kok_neden_raporu.md](g56_egitim_kok_neden_raporu.md), [g57_transfer_teknik_rapor.md](g57_transfer_teknik_rapor.md), [g57_colab_kilavuzu.md](g57_colab_kilavuzu.md) |
| G58–G83 (veri odaklı araştırma, insan doğrulaması, web) | [g58_g70_veri_odakli_iyilestirme_raporu.md](g58_g70_veri_odakli_iyilestirme_raporu.md), [g71_g80_final_optimizasyon_ve_teknik_kapanis.md](g71_g80_final_optimizasyon_ve_teknik_kapanis.md), [g81_etiketleme_analizi_ve_nihai_kapanis.md](g81_etiketleme_analizi_ve_nihai_kapanis.md), [g82_insan_dogrulamali_son_arastirma.md](g82_insan_dogrulamali_son_arastirma.md), [g83_final_web_entegrasyonu_raporu.md](g83_final_web_entegrasyonu_raporu.md) |

**Okurken dikkat:** eski aşama raporlarındaki bazı ifadeler sonraki kanıtlarla güncellenmiştir. Örnekler:

- "Kök neden: etiket tanımı" ifadesi artık hipotez olarak okunmalıdır.
- Deney sayısı bugün 224'tür (54'ü pilot).
- G30–G36'daki "henüz GPU'da çalıştırılmadı" notu, G37'den önceki duruma aittir.
