# G47–G52 — Uygulama kabul raporu

Üretim: `python scripts/build_acceptance_report_g52.py` (kayıtlı JSON'lardan). Tarayıcı: başsız Microsoft Edge + Chrome DevTools Protokolü, http://localhost:8501, ışık teması. Güvenlik: `g51_guvenlik_incelemesi.md`.

## 1. Özet

- Sayfa: 6/6 · senaryo: 25 · görünüm kontrolü: 30 (5 genişlik × 6 sayfa)
- Streamlit istisna kutusu (toplam): **0**
- Sayfa düzeyinde yatay taşma: **0** (yok)
- Ekran görüntüsü: 49 (`reports/figures/uygulama_g52/`)
- Tekil tanılama (G49): 55 örnek, 49 geçerli, 6 gerekçeli ret; sezgisel beklentiyle aynı 33/38; olasılık toplamları 1: True; yıldız modeli: True; medyan çıkarım 21.2 ms
- Toplu CSV kenar durumları (G50): 17/17 uyumlu, beklenmeyen istisna 0

## 2. Sayfalar (1440 px) ve yükleme süreleri

| Sayfa | Yol | Başlık | Yükleme (sn) | İstisna |
|---|---|---|---|---|
| genel_bakis | `/` | Müşteri yorumlarından ölçülebilir memnuniyet içgörüsü | 24.67 | 0 |
| yorum_analizi | `/yorum-analizi` | Tek bir yorumu analiz edin | 3.63 | 0 |
| toplu_analiz | `/toplu-analiz` | CSV dosyasındaki yorumları toplu sınıflandırın | 3.63 | 0 |
| urun_analitigi | `/urun-analitigi` | Ürün ve müşteri memnuniyeti | 3.65 | 0 |
| model_laboratuvari | `/model-laboratuvari` | Deneyler, karşılaştırmalar ve nihai seçim | 3.66 | 0 |
| sistem | `/sistem` | Mimari, veri güvenceleri ve sorumlu kullanım | 3.68 | 0 |

Yükleme süresi = gezinme + Streamlit çalışmasının bitmesi (harness'in 3 sn sabit bekleme payı dahil); ilk sayfa model/önbellek ısınmasını içerir.

## 3. Senaryolar

| Senaryo | Sonuç | Uyarılar / notlar | İstisna |
|---|---|---|---|
| tekil: olumlu | Olumlu · Kalibre edilmiş güven |  | 0 |
| tekil: olumsuz | Olumsuz · Kalibre edilmiş güven |  | 0 |
| tekil: notr | Nötr · Kalibre edilmiş güven | Model bu tahminden emin değil. Validation kümesinde 'Düşük' güvenli tahminlerin yaklaşık %62'i doğruydu (bağım / Yorum zıtlık bağlacı içeriyor (ör. 'ama'); hem olumlu hem olumsuz görüş barındırabilir. Model tek bir genel du | 0 |
| tekil: karisik | Nötr · Kalibre edilmiş güven | Model bu tahminden emin değil. Validation kümesinde 'Düşük' güvenli tahminlerin yaklaşık %62'i doğruydu (bağım / Yorum zıtlık bağlacı içeriyor (ör. 'ama'); hem olumlu hem olumsuz görüş barındırabilir. Model tek bir genel du | 0 |
| tekil: ironi | Olumlu · Kalibre edilmiş güven | Orta güvenli tahmin. Validation kümesinde 'Orta' güvenli tahminlerin yaklaşık %92'i doğruydu (bağımsız test de | 0 |
| tekil: yalniz_emoji | Olumlu · Model olasılığı (girdi uyarısı nedeniyle güvenilmez) | Güven düzeyi girdi uyarısı nedeniyle 'Düşük' olarak sınırlandı; bu yorumun bir insan tarafından incelenmesi ön / Yorum yalnızca emoji içeriyor. Bu tür yorumlar eğitim verisinde çok nadir ve neredeyse tamamı olumlu; model ol | 0 |
| tekil: anlamsiz |  | Metindeki sözcüklerin hiçbiri eğitim verisinde görülmedi (rastgele karakterler veya Türkçe dışı metin olabilir | 0 |
| tekil: yalniz_rakam |  | Metin harf içermiyor (yalnızca rakam, noktalama veya sembol). Lütfen bir müşteri yorumu yazın. | 0 |
| tekil: yildiz_deneysel | Nötr · Kalibre edilmiş güven · Kalibre edilmiş güven  %67 | Model bu tahminden emin değil. Validation kümesinde 'Düşük' güvenli tahminlerin yaklaşık %62'i doğruydu (bağım | 0 |
| toplu: demo | 29 · %27,6 · 9 · 1,2 sn | 1 satırda yorum boş; bu satırlar 'Geçersiz' olarak işaretlenecek. | 0 |
| toplu: formul_enjeksiyonu | 2 · %0,0 · 2 · 231 ms |  | 0 |
| toplu: bos_ve_anlamsiz_satirlar | 2 · %0,0 · 1 · 156 ms |  | 0 |
| toplu: gecerli_cp1254 | 3 · %33,3 · 0 · 182 ms |  | 0 |
| toplu: bos_dosya | başlat düğmesi yok | Dosya boş. | 0 |
| toplu: satir_siniri_asimi_2001 | başlat düğmesi yok | Satır sayısı 2.000 sınırını aşıyor. Dosyayı bölerek yükleyin. | 0 |
| toplu: ikili_dosya | başlat düğmesi yok | CSV okunamadı (ParserError). Ayırıcıyı ve tırnak işaretlerini kontrol edin. | 0 |
| ürün analitiği: uyumu hesapla | Ürün 527 Filtreye uyan · Yorum 101.665 Filtreye uyan ürünlerde · Ağırlıklı ortalama puan 4,58 ★ Yorum sayısıyla ağırlıklı · Olumsuz pay (medyan ürün) %2,0 Yıldızdan türetilmiş · Puan–metin uyumu %93,3 150 yorum · 5,6 sn |  | 0 |
| model laboratuvarı sekmesi: Karşılaştırma |  |  | 0 |
| model laboratuvarı sekmesi: Sınıf bazında F1 |  |  | 0 |
| model laboratuvarı sekmesi: Karışıklık matrisleri |  |  | 0 |
| model laboratuvarı sekmesi: Eğitim eğrileri |  |  | 0 |
| model laboratuvarı sekmesi: Genelleme |  |  | 0 |
| model laboratuvarı sekmesi: Nihai seçim |  |  | 0 |
| model laboratuvarı sekmesi: Bağımsız test |  |  | 0 |
| model laboratuvarı sekmesi: Geliştirme bulguları (G17–G23) |  |  | 0 |

## 4. Görünüm genişlikleri

| Genişlik | Sayfa | Yatay taşma (px) | Görünüm dışına uzanan öğe* | İstisna |
|---|---|---|---|---|
| 1440 | genel_bakis | 0 | 0 | 0 |
| 1440 | yorum_analizi | 0 | 0 | 0 |
| 1440 | toplu_analiz | 0 | 0 | 0 |
| 1440 | urun_analitigi | 0 | 0 | 0 |
| 1440 | model_laboratuvari | 0 | 0 | 0 |
| 1440 | sistem | 0 | 0 | 0 |
| 1280 | genel_bakis | 0 | 0 | 0 |
| 1280 | yorum_analizi | 0 | 0 | 0 |
| 1280 | toplu_analiz | 0 | 0 | 0 |
| 1280 | urun_analitigi | 0 | 0 | 0 |
| 1280 | model_laboratuvari | 0 | 0 | 0 |
| 1280 | sistem | 0 | 0 | 0 |
| 1024 | genel_bakis | 0 | 0 | 0 |
| 1024 | yorum_analizi | 0 | 0 | 0 |
| 1024 | toplu_analiz | 0 | 0 | 0 |
| 1024 | urun_analitigi | 0 | 0 | 0 |
| 1024 | model_laboratuvari | 0 | 3 | 0 |
| 1024 | sistem | 0 | 0 | 0 |
| 768 | genel_bakis | 0 | 0 | 0 |
| 768 | yorum_analizi | 0 | 0 | 0 |
| 768 | toplu_analiz | 0 | 0 | 0 |
| 768 | urun_analitigi | 0 | 0 | 0 |
| 768 | model_laboratuvari | 0 | 3 | 0 |
| 768 | sistem | 0 | 0 | 0 |
| 390 | genel_bakis | 0 | 0 | 0 |
| 390 | yorum_analizi | 0 | 0 | 0 |
| 390 | toplu_analiz | 0 | 0 | 0 |
| 390 | urun_analitigi | 0 | 0 | 0 |
| 390 | model_laboratuvari | 0 | 15 | 0 |
| 390 | sistem | 0 | 0 | 0 |

*Tablo, grafik ve kod blokları hariç; sayfa taşması 0 iken > 0 olan değerler kendi yatay kaydırma kabındaki öğelerdir (sekme çubuğu, geniş tablolar) — 390 px ekran görüntüsünde görsel olarak doğrulandı.

## 5. Bulgular ve işlem

| # | Bulgu | Önem | İşlem |
|---|---|---|---|
| 1 | Girdi uyarısıyla 'Düşük'e sınırlanan tahminde (ör. 👎) büyük 'Kalibre edilmiş güven %93' göstergesi ve 'sınıflar arasında kararsız' metni çelişkiliydi | Orta (yanıltıcı) | **Düzeltildi** (G48): etiket 'Model olasılığı (girdi uyarısı nedeniyle güvenilmez)', gerekçe girdi türü; regresyon testi; tarayıcıda doğrulandı |
| 2 | Model ironiyi yanlış sınıflandırır (G49 #28, #29) | Model sınırlılığı | Raporlandı; model değiştirilmedi |
| 3 | 'Ne çok iyi ne de çok kötü.' → Olumsuz | Model sınırlılığı | Raporlandı |
| 4 | Dosya yükleyici metni İngilizce (Streamlit yerleşik) | Düşük | Çerçeve sınırı; belgelendi |
| 5 | CSV'deki tamamen boş satırlar satır sayılmaz | Düşük | Standart CSV davranışı; belgelendi |
| 6 | Kabul betiğinin ilk sürümü uyarıları `stAlert` ile arıyordu (uygulama `.str-note` kullanır) | Test aracı | Betik düzeltildi |

## 6. Ekran görüntüsü dizini

| Dosya | İçerik |
|---|---|
| `1280_genel_bakis.png` | 1280 px görünüm: genel bakis |
| `1280_model_laboratuvari.png` | 1280 px görünüm: model laboratuvari |
| `1280_sistem.png` | 1280 px görünüm: sistem |
| `1280_toplu_analiz.png` | 1280 px görünüm: toplu analiz |
| `1280_urun_analitigi.png` | 1280 px görünüm: urun analitigi |
| `1280_yorum_analizi.png` | 1280 px görünüm: yorum analizi |
| `1440_genel_bakis.png` | 1440 px tam sayfa: genel bakis |
| `1440_model_laboratuvari.png` | 1440 px tam sayfa: model laboratuvari |
| `1440_sistem.png` | 1440 px tam sayfa: sistem |
| `1440_toplu_analiz.png` | 1440 px tam sayfa: toplu analiz |
| `1440_urun_analitigi.png` | 1440 px tam sayfa: urun analitigi |
| `1440_yorum_analizi.png` | 1440 px tam sayfa: yorum analizi |
| `390_genel_bakis.png` | 390 px (telefon) tam sayfa: genel bakis |
| `390_model_laboratuvari.png` | 390 px (telefon) tam sayfa: model laboratuvari |
| `390_sistem.png` | 390 px (telefon) tam sayfa: sistem |
| `390_toplu_analiz.png` | 390 px (telefon) tam sayfa: toplu analiz |
| `390_urun_analitigi.png` | 390 px (telefon) tam sayfa: urun analitigi |
| `390_yorum_analizi.png` | 390 px (telefon) tam sayfa: yorum analizi |
| `768_genel_bakis.png` | 768 px tam sayfa: genel bakis |
| `768_model_laboratuvari.png` | 768 px tam sayfa: model laboratuvari |
| `768_sistem.png` | 768 px tam sayfa: sistem |
| `768_toplu_analiz.png` | 768 px tam sayfa: toplu analiz |
| `768_urun_analitigi.png` | 768 px tam sayfa: urun analitigi |
| `768_yorum_analizi.png` | 768 px tam sayfa: yorum analizi |
| `model_lab_sekme_1.png` | Model Laboratuvarı sekmesi: lab sekme 1 |
| `model_lab_sekme_2.png` | Model Laboratuvarı sekmesi: lab sekme 2 |
| `model_lab_sekme_3.png` | Model Laboratuvarı sekmesi: lab sekme 3 |
| `model_lab_sekme_4.png` | Model Laboratuvarı sekmesi: lab sekme 4 |
| `model_lab_sekme_5.png` | Model Laboratuvarı sekmesi: lab sekme 5 |
| `model_lab_sekme_6.png` | Model Laboratuvarı sekmesi: lab sekme 6 |
| `model_lab_sekme_7.png` | Model Laboratuvarı sekmesi: lab sekme 7 |
| `model_lab_sekme_8.png` | Model Laboratuvarı sekmesi: lab sekme 8 |
| `tekil_anlamsiz.png` | Yorum Analizi senaryosu: anlamsiz |
| `tekil_ironi.png` | Yorum Analizi senaryosu: ironi |
| `tekil_karisik.png` | Yorum Analizi senaryosu: karisik |
| `tekil_notr.png` | Yorum Analizi senaryosu: notr |
| `tekil_olumlu.png` | Yorum Analizi senaryosu: olumlu |
| `tekil_olumsuz.png` | Yorum Analizi senaryosu: olumsuz |
| `tekil_yalniz_emoji.png` | Yorum Analizi senaryosu: yalniz emoji |
| `tekil_yalniz_rakam.png` | Yorum Analizi senaryosu: yalniz rakam |
| `tekil_yildiz_deneysel.png` | Yorum Analizi senaryosu: yildiz deneysel |
| `toplu_bos_dosya.png` | Toplu analiz senaryosu: bos dosya |
| `toplu_bos_ve_anlamsiz_satirlar.png` | Toplu analiz senaryosu: bos ve anlamsiz satirlar |
| `toplu_demo.png` | Toplu analiz senaryosu: demo |
| `toplu_formul_enjeksiyonu.png` | Toplu analiz senaryosu: formul enjeksiyonu |
| `toplu_gecerli_cp1254.png` | Toplu analiz senaryosu: gecerli cp1254 |
| `toplu_ikili_dosya.png` | Toplu analiz senaryosu: ikili dosya |
| `toplu_satir_siniri_asimi_2001.png` | Toplu analiz senaryosu: satir siniri asimi 2001 |
| `urun_analitigi_uyum.png` | Ürün Analitiği — puan–metin uyumu: analitigi uyum |
