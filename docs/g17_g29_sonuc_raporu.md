# G17–G29 Uygulama Sonuç Raporu

**Kapsam:** G17–G29 görevlerinin uygulaması ve teknik doğrulaması.

**Ortam:**

- Tarih: 2026-12-13.
- Dal: `g17-iyilestirme`.
- Geri dönüş noktası: etiket `v1.0-g15`.
- Bu rapor akademik raporun yerine geçmez. Akademik rapor ve sunum, talimat gereği henüz hazırlanmadı.

**Değerlendirme kümelerinin adlandırılması:**

| Ad | Kayıt | Kullanım |
|---|---:|---|
| **validation** | 15.949 | Geliştirme kümesi. G09'dan bu yana çok sayıda yapılandırmada kullanıldı; iyimser olabilir. |
| **dev** | 7.441 | Train içi, grup-ayrık ayrım. |
| **orijinal test** | 15.946 | G10'da bir kez görüldü. G17 sonrası yalnızca K2 için bir kez daha okundu. |

- Hiçbir yeni aday orijinal testte değerlendirilmedi.
- Validation sonuçları ile test sonuçları eşdeğermiş gibi karşılaştırılmaz.
- Elimizde dokunulmamış bağımsız bir test kümesi yoktur.

---

## 1. Yönetici özeti

- **Model seçimi:** Önceden kaydedilmiş protokolle üç tohum, bir çok görevli model, bir tohum topluluğu ve sonradan
  logit ofseti denendi. Hiçbir aday terfi kuralını geçmedi, bu yüzden dondurulmuş **G092-T02 korunuyor**.
- **Tohum kararlılığı:** T02 şanslı bir tohum değil. Aynı tarifin üç tohumluk validation Macro-F1 değeri
  0,6893 ± 0,0047, T02 ise 0,6922.
- **Nötr sınıfı:** Asıl zayıflık olmaya devam ediyor. Validation F1 aralığı 0,38–0,40.
- **"%0 güvenilirlik" hatası:** Kök nedeni bulundu ve giderildi. Artık sıcaklık ölçeklemesiyle kalibre edilmiş
  olasılık gösteriliyor ve hiçbir tahmin 0 almıyor. Önceden kayıtlı ECE kuralı ise karşılanmadı; bu açıkça
  raporlandı.
- **Girdi kapısı:** Anlamsız girdiler (rastgele harf, yalnızca rakam veya noktalama, Almanca cümle) artık modele
  gönderilmiyor. Validation'da reddedilen kayıt oranı %0,019.
- **5 yıldız tahmini:** Gerçek bir 1–5 yıldız tahmini (G21-MT yıldız başlığı) önceden kaydedilen ölçütü validation'da
  geçti: QWK 0,775 [0,762; 0,787]. Arayüzde deneysel ve isteğe bağlı olarak sunuluyor. 2★ ve 4★ tahminleri zayıf
  (F1 0,25 ve 0,32).
- **K2 araştırma sorusu:** Önceden planlandığı gibi bir kez orijinal testte yanıtlandı. Karakter TF-IDF'in üstün
  olduğuna dair kanıt yok. Dengeli LR'de kelime TF-IDF'i küçük bir farkla önde: Macro-F1 +0,011 [+0,0007; +0,021].
- **Kullanıcı gerektiren tek açık:** K1, 60 kayıtlık insan incelemesi. Araç hazır, ancak etiketleme yapılmadı.
- **Testler:** 162'den 216'ya çıktı ve hepsi geçiyor.
- **Arayüz denetimi:** 1440, 1024, 768 ve 390 px genişliklerinde hiçbir sayfada yatay taşma veya hata kutusu yok.
- **Performans:** Tek yorum tahmini ortanca 21 ms.
- **Git:** Push yapılmadı, uzak depo oluşturulmadı.

## 2. G17–G29 görev durum tablosu

| Görev | Durum | Kanıt |
|---|---|---|
| G17 Koruma ve deney protokolü | ✅ | `v1.0-g15`, [g17_deney_protokolu.md](g17_deney_protokolu.md) |
| G18 K2 testi, veri sözlüğü | ✅ | [k2_kelime_karakter.md](k2_kelime_karakter.md), [veri_sozlugu.md](veri_sozlugu.md) |
| G19 İnsan inceleme aracı | ✅ (araç) / ⛔ (etiketleme) | `start_insan_inceleme.bat`, `tests/test_human_review.py` |
| G19 Etiket gürültüsü | ✅ | `reports/metrics/g19_etiket_kalitesi.json` |
| G20 Overfitting ve genelleme | ✅ | `g21_model_gelistirme.json → recipe_learning_behaviour`, [g19_g28 §3](g19_g28_iyilestirmeler.md) |
| G21 Model geliştirme (R43, R44, MT, PH, ENS) | ✅ (LS/LA yalnızca GPU iş akışında) | `reports/metrics/g21_model_gelistirme.json` |
| G22 5 yıldız tahmini | ✅ (deneysel) | `src/sentimenttr/resources/star_model_G21-MT.json` |
| G23 Kalibrasyon, girdi kalitesi | ✅ (ECE kuralı karşılanmadı) | `g23_kalibrasyon.json`, `g23_girdi_kalitesi.json` |
| G24 Davranış testi ve açıklanabilirlik | ✅ (6/7 ölçüt) | [g24_saglamlik.md](g24_saglamlik.md), `g24_saglamlik.json` |
| G25 Müşteri deneyimi analitiği | ✅ | `products.py`, `overview.py` |
| G26 Uygulama iyileştirmeleri | ✅ | `reports/figures/uygulama/` |
| G27 Artefakt güveni, temiz kurulum, defterler | ✅ | `model_registry.py`, `g27_temiz_kurulum.json`, `g27_defter_calistirma.json` |
| G28 Test, uçtan uca doğrulama, performans | ✅ | `g28_gorunum_denetimi.json`, `g28_performans.json` |
| G29 Entegrasyon ve belgeler | ✅ | Bu rapor, g17_g29_ilerleme.md (geliştirme kaydı, yayımlanmadı) |

## 3. Tamamlanan görevler

Ayrıntılar §5–§32'dedir. Özet:

- **G17:** Protokol önceden kaydedildi.
- **G18:** K2 testi tamamlandı ve veri sözlüğü yazıldı.
- **G19:** İnsan inceleme aracı hazırlandı ve Confident Learning analizi yapıldı.
- **G20–G21:** CPU'da üç BERTurk koşusu yapıldı (her biri ≈ 4,2–4,7 saat); aday analizi tamamlandı.
- **G22:** Klasik taban modeller kuruldu; çok görevli yıldız başlığı değerlendirildi ve deneysel arayüz özelliği
  eklendi.
- **G23:** Kalibrasyon kök neden analizi ve düzeltmesi yapıldı; girdi kapısı eklendi.
- **G24:** İki davranış seti (v1: 80 madde, v2: 48 madde) çalıştırıldı ve açıklama sadakati sınandı.
- **G25:** Wilson güven aralıkları, doğrulanmamış konu keşfi ve yorum düzeyi ifadeler eklendi.
- **G26:** Altı sayfa güncellendi.
- **G27:** Hash doğrulamalı model kaydı, temiz ortam kurulumu ve defter çalıştırma tamamlandı.
- **G28:** Görünüm denetimi, performans ölçümü ve ekran görüntüleri tamamlandı.
- **G29:** Belgeler güncellendi.

## 4. Kısmi ve bloke görevler

| Öğe | Durum | Neden |
|---|---|---|
| K1 / R15 insan incelemesi | ⛔ Bloke | Gerçek insan etiketlemesi gerekiyor. Yapay zekâ etiketi insan etiketi yerine konmadı. |
| G21-LS, G21-LA | Kısmi | Kod ve GPU iş akışı hazır. CPU'da her koşu ≈ 4,5 saat sürdüğü için çalıştırılmadı. |
| G23 ECE kuralı | Karşılanmadı | Kalibre ECE 0,0181. Kural "izotonik ECE + 0,005 = 0,0121" idi; sonuç raporlandı, kural değiştirilmedi. |
| G24 R-V1 | Karşılanmadı | Uyum 70/80'den 67/80'e düştü. Nedeni, girdi kapısının 3 anlamsız maddeyi reddetmesi; model tahmini hiçbir maddede değişmedi. |
| Sıfırdan yeniden üretim | Yapılmadı | Kaggle verisinin indirilmesi ve GPU eğitimi gerekir. Temiz kurulum mevcut yerel veri ve modellerle yapıldı. |
| Akademik rapor ve sunum | Bilinçli olarak yapılmadı | Talimat gereği. |

## 5. G16 bulgularının kapanış matrisi

Kaynak: `.tmp/g16/G16_denetim_raporu.md` §18 (yerel, Git dışı).

| Kod | Bulgu | Durum | Kanıt |
|---|---|---|---|
| K1 | R15 elle inceleme yapılmadı (0/60) | ⛔ Açık. Araç hazır, etiketleme kullanıcıda | §6 |
| K2 | Kelime/karakter test karşılaştırması yok | ✅ Kapandı | §7 |
| O1 | GitHub'dan modelle yeniden üretim yolu yok | ✅ Kapandı (b seçeneği): hash doğrulamalı `model_registry register --trust` ve GPU iş akışı. Ağırlıkların yayımlanması sizin kararınız | §25 |
| O2 | Anlamsız girdilerde yüksek güven | ✅ Kapandı: girdi kapısı, uyarılı girdide güven en fazla "Düşük" | `g23_girdi_kalitesi.json`, G24 R-GATE 3/3 |
| O3 | Güvenilirlik 0,0 çıkıyor | ✅ Kapandı: sıcaklık ölçekleme, en düşük olası değer 1/3 | §18 |
| O4 | İronide yüksek güvenli hata | ⚠ Belgelendi: sınır olarak kalıyor (v2'de ironi 0/2 doğru) | [g24_saglamlik.md](g24_saglamlik.md) |
| O5 | Tek tohum | ✅ Kapandı: 3 tohum | §13 |
| O6 | Defter çıktısı ve temiz kurulum kanıtı yok | ✅ Kapandı | §26, §27 |
| M1 | Mobilde kenar çubuğu içeriği örtüyor | ✅ Kapandı | `g28_gorunum_denetimi.json` |
| M2 | "Memnun müşteri payı" ifadesi | ✅ Kapandı: "4–5 yıldızlı yorumların oranı" | `overview.py` |
| M3 | Regex uyarısı | ✅ Kapandı (kaynağında, bastırılmadı) | `error_analysis.py` |
| M4 | Ayrı veri sözlüğü yok | ✅ Kapandı | [veri_sozlugu.md](veri_sozlugu.md) |
| M5 | Toplu analizde tekrar bildirimi yok | ✅ Kapandı | `batch.py`, `06_toplu_analiz_sonuc.png` |
| M6 | Çelişkili kayıtlarda G00 sapması açık değil | ⚠ Kısmi: [on_isleme.md](on_isleme.md)'de belgeli; akademik rapora sapma tablosu girilecek | — |
| M7 | Ürün oranlarında güven aralığı yok | ✅ Kapandı (Wilson) | `products.py` |
| U3 | Alan dışı girdide "Yüksek güven" rozeti | ✅ Kapandı (girdi kapısı) | G24 R-GATE |
| U5, C1 | Dosya yükleyici metni İngilizce | Açık: Streamlit sınırlaması, belgelendi | README "Bilinen sınırlamalar" |
| — | T03 (5 yıldız başlığı) hiç çalıştırılmamıştı | ✅ Kapandı: G21-MT | §17 |

## 6. K1 manuel inceleme durumu

- **Durum: yapılmadı (0/60).** Yapay zekâ ile etiketleme yapılmadı ve sonuç raporlanmadı.
- **Araç:** `start_insan_inceleme.bat` dosyasını çift tıklayın; tarayıcıda http://localhost:8502 açılır. Kaynak kodu
  `src/sentimenttr/app/review_main.py`.
- **Aşama 1 — kör etiketleme:** yıldız, model tahmini ve güven gizlidir.
- **Aşama 2 — karşılaştırma:** 60 kaydın tamamı etiketlenince açılır.
- **Özet komutu:** `.\.venv\Scripts\python.exe -m sentimenttr.human_review --summary` →
  `reports/metrics/g19_insan_inceleme.json`.
- **Tahmini süre:** 1,5–2 saat.

## 7. K2 kelime–karakter araştırma sonucu

**Kapsam:**

- Değerlendirme kümesi: orijinal test, 15.946 kayıt.
- Kullanıcı onayıyla, test sonuçları G10'da görüldükten sonra, bir kez okundu.
- Modeller: dondurulmuş G08 E01–E06.
- Kanıt: `reports/metrics/k2_word_char_test.json`, [k2_kelime_karakter.md](k2_kelime_karakter.md).

| Karşılaştırma | ΔMacro-F1 [%95 GA] | McNemar p (Holm) |
|---|---|---|
| E02 − E05, dengeli LR (birincil) | +0,0106 [+0,0007; +0,0210] | 6,5·10⁻⁹ |
| E01 − E04, standart LR | −0,0027 [−0,0140; +0,0084] | 0,63 |
| E03 − E06, MNB | +0,0091 [−0,0037; +0,0214] | 0,027 |

**Sonuç:**

- Karakter TF-IDF'in üstünlüğüne dair kanıt yok.
- Dengeli LR'de kelime TF-IDF'i küçük ama ayırt edilebilir bir farkla önde.
- Sonuç hiçbir model seçimini etkilemedi.

## 8. Orijinal akademik gereksinimlerin son durumu

Kod numaraları G16 §3'teki gereksinim listesine aittir.

| Kod | Gereksinim | G16 | Şimdi |
|---|---|---|---|
| R1–R6, R8, R9, R11–R14 | Veri, ETL, ayrım, modeller, test | VERIFIED | VERIFIED (değişmedi) |
| R7 | Çelişkili tekrarların ayıklanması | PARTIAL (belgelenmiş sapma) | PARTIAL: aynı sapma; akademik rapora sapma tablosu girilmeli |
| R10 | Kelime/karakter karşılaştırması | PARTIAL | **VERIFIED** (K2) |
| R15 | Puan–metin uyumsuzluğunun elle incelenmesi | MISSING | **MISSING**: araç hazır, insan bekleniyor |
| R16 | Kod, ETL, veri sözlüğü, rapor | PARTIAL | PARTIAL: veri sözlüğü tamam, akademik rapor ertelendi |
| R17 | Yapay zekâ beyanı | PARTIAL | PARTIAL: README'de var, rapor ertelendi |

## 9. Veri kalitesi ve etiket gürültüsü analizi

**Yöntem ve kapsam:**

- Değerlendirme kümesi: yalnızca train, 74.409 kayıt.
- 5 katlı grup-ayrık çapraz doğrulama ve Confident Learning (OOF Macro-F1 0,621).
- Kanıt: `reports/metrics/g19_etiket_kalitesi.json`.
- Etiket değiştirilmedi, örnek silinmedi.

| Sınıf | Kayıt | Şüpheli payı | En sık önerilen sınıf |
|---|---:|---:|---|
| Olumsuz | 4.131 | %21,4 | Nötr |
| Nötr | 3.610 | %24,5 | Olumsuz / Olumlu |
| Olumlu | 66.668 | %10,0 | Nötr |

**Bulgular:**

- Yıldıza göre şüpheli payı: 2★ %33,6 ve 4★ %28,7 ile en yüksek, 5★ %7,2 ile en düşük.
- Kesin metin grupları bölümler arasında ayrık.
- Kısa kalıpların ("çok güzel" vb.) oluşturduğu yakın tekrar alt grubu validation'ın %12,8'i. Bu grupta T02
  Macro-F1 0,661, geri kalanında 0,692. Yakın tekrarlar başarıyı şişirmiyor.

**Sınır:** Bayraklar zayıf bir modelin görüşüdür. Gerçek gürültü oranı ancak insan etiketlemesiyle ölçülebilir.

## 10. Overfitting ve genelleme analizi

**Kapsam:**

- Değerlendirme: eğitim izleme örneklemi (fit'ten 5.000 kayıt) ve dev (7.441 kayıt).
- Kanıt: `artifacts/models/g21/*/learning_curves.csv` (yerel, Git dışı) ve
  `g21_model_gelistirme.json → recipe_learning_behaviour`.

**İzleme metriği karşılaştırılabilir:**

- İki küme aynı `eval()` moduyla ve aynı metrik işleviyle değerlendiriliyor.
- Sınıf bileşimleri benzer: izleme %89,9 / %5,8 / %4,3, dev %89,6 / %5,6 / %4,9.

| Koşu | İzleme Macro-F1 (son) | Dev Macro-F1 (son) | Açık | En iyi epok | Dev Nötr F1 aralığı |
|---|---:|---:|---:|---:|---|
| T02 (tohum 42) | 0,841 | 0,694 | 0,147 | 3 | 0,328–0,386 |
| G21-R43 (tohum 43) | 0,851 | 0,699 | 0,152 | 2 | 0,334–0,397 |
| G21-R44 (tohum 44) | 0,848 | 0,697 | 0,151 | 2 | 0,378–0,401 |

**Yorum:**

- Açık her tohumda 0,15 civarında; bu ezberlemedir, ölçüm yapaylığı değildir.
- Dev kaybı en düşük değerine 2. epokta ulaştı; 3. epok genellemeyi iyileştirmedi.
- Model, eğitim skoruna göre seçilmedi.

## 11. Denenen bütün yeni modeller

Değerlendirme kümesi: validation.

| Kimlik | Tanım | Donanım |
|---|---|---|
| G21-R43, G21-R44 | T02 tarifi, tohum 43 ve 44 | CPU fp32 (T02: Colab T4 fp16) |
| G21-MT | Ortak kodlayıcı, 3 sınıf başlığı ve 5 yıldız başlığı (λ = 0,5), tohum 42 | CPU fp32 |
| G21-PH | T02 ile dev'de seçilen sınıf logit ofseti (−1,3 / +0,1 / 0) | Eğitimsiz |
| G21-ENS | R42 (T02), R43 ve R44 olasılık ortalaması | Eğitimsiz |
| G22 tabanları | Hep 5★, eğitim önceliği, TF-IDF + dengeli LR (5 sınıf), TF-IDF + Ridge | CPU |
| G23 kalibrasyon | Sıcaklık ve vektör ölçekleme | CPU |

Çalıştırılmayanlar: G21-LS ve G21-LA (GPU iş akışında hazır).

## 12. Başarılı ve başarısız deneyler

**Başarılı:**

- Sıcaklık kalibrasyonu: NLL 0,2369 → 0,2313, ECE 0,0258 → 0,0181, karar değişimi %0.
- G21-MT yıldız başlığı: QWK 0,775; en iyi taban 0,650.
- Girdi kapısı.
- Tohum kararlılığının ölçülmesi.

**Başarısız (terfi kuralı karşılanmadı):**

- G21-PH.
- G21-ENS.
- G21-MT 3 sınıf başlığı.
- Vektör ölçekleme: Macro-F1'i 0,656'ya düşürdüğü için reddedildi.
- ECE kuralı.
- R-V1.

**Davranış testinde başarısız maddeler:**

- İroni: 0/2.
- "ne … ne …" yapısı: v2-17.
- Türkçe karakter katlama: v2-12.

## 13. Çoklu seed sonuçları

Değerlendirme kümesi: validation, 15.949 kayıt. Kanıt: `g21_model_gelistirme.json → recipe_seeds`.

| Koşu | Macro-F1 | Olumsuz F1 | Nötr F1 | Olumlu F1 | Dengeli doğruluk | Doğruluk |
|---|---:|---:|---:|---:|---:|---:|
| T02 (42, GPU) | 0,6922 | 0,7194 | 0,3905 | 0,9667 | 0,7065 | 0,9216 |
| R43 (43, CPU) | 0,6918 | 0,7281 | 0,3831 | 0,9642 | 0,7189 | 0,9177 |
| R44 (44, CPU) | 0,6838 | 0,7070 | 0,3835 | 0,9609 | 0,7130 | 0,9100 |
| **Ortalama ± ss** | **0,6893 ± 0,0047** | 0,7182 ± 0,0106 | 0,3857 ± 0,0042 | 0,9639 ± 0,0029 | 0,7128 ± 0,0062 | 0,9164 ± 0,0059 |

Tohum varyansı GPU fp16 ile CPU fp32 arasındaki donanım farkını da içerir.

## 14. Sınıf bazlı performans karşılaştırmaları

**Kapsam:**

- Değerlendirme kümesi: validation.
- Karşılaştırma: T02'ye karşı eşli grup bootstrap (`text_group_id`, 2.000 tekrar).
- Kanıt: `g21_model_gelistirme.json → candidates`.

| Aday | Macro-F1 | Olumsuz | Nötr | Olumlu | Dengeli doğ. | ΔMacro-F1 %95 GA | ΔOlumlu F1 %95 GA |
|---|---:|---:|---:|---:|---:|---|---|
| T02 (referans) | 0,6922 | 0,7194 | 0,3905 | 0,9667 | 0,7065 | — | — |
| G21-PH | 0,6938 | **0,7099** | 0,4051 | 0,9663 | **0,7037** | [−0,0057; +0,0086] | [−0,0007; −0,0000] |
| G21-ENS | 0,6949 | 0,7240 | 0,3954 | 0,9653 | 0,7149 | [−0,0037; +0,0092] | [−0,0023; −0,0005] |
| G21-MT | 0,6950 | 0,7199 | 0,4004 | 0,9647 | 0,7195 | [−0,0064; +0,0112] | [−0,0034; −0,0007] |

**Sınıf düzeyinde gerilemeler (gizlenmedi):**

- Olumlu F1 üç adayda da küçük ama istatistiksel olarak ayırt edilebilir biçimde düştü (−0,0004 ile −0,0020).
- PH'de Olumsuz F1 0,0095 ve dengeli doğruluk 0,0028 düştü.

## 15. Eski ve yeni model karşılaştırması

- **Etkin model değişmedi:** G092-T02. Değişen, modelin etrafındaki katmanlar:
  - kalibrasyon;
  - girdi kapısı;
  - deneysel yıldız başlığı.
- **Orijinal test değerleri (G10, değişmedi):** T02 doğruluk 0,9183, Macro-F1 0,6773 [0,6586; 0,6953], dengeli
  doğruluk 0,6941, F1 0,704 / 0,362 / 0,966. Kaynak: `reports/metrics/final_test_evaluation.json`.
- **Kalibrasyon testte ölçülmedi:** Kalibrasyon sınıf kararını değiştirmediği için T02'nin test sınıflandırma
  metrikleri aynen geçerlidir. Kalibrasyon metrikleri ise testte ölçülmedi.
- **Yeni adaylar:** Yalnızca validation'da değerlendirildiler, yani orijinal test değerleriyle doğrudan
  karşılaştırılamazlar.

## 16. Yeni model seçimi veya mevcut modelin korunma gerekçesi

Protokol §5 terfi kuralının beş koşulu vardır. Hiçbir aday 1. ve 4. koşulu sağlamadı:

| Koşul | Eşik | En iyi aday (G21-MT) |
|---|---|---|
| 1. Macro-F1 eşiği (tek tohumlu aday) | Tohum aralığı üst ucu + 0,01 = 0,7022 | 0,6950 |
| 4. Bootstrap GA'sı sıfırı dışlamalı | — | [−0,0064; +0,0112], sıfırı içeriyor |

**Karar:** T02 korunur. Kanıt: `g21_model_gelistirme.json → decision`.

## 17. Beş yıldız tahmini sonuçları

**Kapsam:**

- Değerlendirme kümesi: validation (15.949 kayıt); test kullanılmadı.
- Gösterim ölçütü önceden kaydedildi (protokol §6): QWK ≥ 0,60, 1★ F1 ≥ 0,50 ve 5★ F1 ≥ 0,50.
- Kanıt: `g21_model_gelistirme.json → five_star`, `src/sentimenttr/resources/star_model_G21-MT.json`.

| Model | QWK | Macro-F1 | Doğruluk | ±1 doğ. | MAE | F1 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hep 5★ / eğitim önceliği | 0,000 | 0,176 | 0,783 | 0,896 | — | 0 | 0 | 0 | 0 | 0,878 |
| TF-IDF + dengeli LR | 0,619 | 0,421 | 0,681 | 0,913 | — | 0,530 | 0,186 | 0,276 | 0,282 | 0,831 |
| TF-IDF + Ridge (yuvarlanmış) | 0,650 | 0,362 | 0,716 | 0,951 | 0,404 (sürekli) | 0,223 | 0,206 | 0,251 | 0,268 | 0,864 |
| **G21-MT yıldız başlığı** | **0,775** | **0,502** | 0,783 | 0,963 | 0,268 (en olası) / 0,409 (beklenen) | **0,651** | 0,250 | 0,386 | 0,320 | **0,900** |

**Belirsizlik (grup bootstrap %95 GA, 1.000 tekrar):**

| Metrik | %95 GA |
|---|---|
| QWK | [0,762; 0,787] |
| 1★ F1 | [0,618; 0,683] |
| 5★ F1 | [0,896; 0,905] |

**Yorum ve tutarlılık:**

- G21-MT gösterim ölçütünü geçiyor.
- Karışıklık matrisinde 4★'lerin %51'i 5★ olarak tahmin ediliyor.
- Yıldız başlığının duygu grubu ile aynı modelin 3 sınıf başlığı kayıtların %97,9'unda uyuşuyor.

**Arayüzdeki sunum:**

- Arayüz, etkin T02 modeli ile yıldız başlığı arasındaki uyuşmazlığı ayrıca gösteriyor.
- Ayrı ayrı gösterilen değerler: en olası yıldız, beklenen yıldız, müşterinin verdiği puan, 3 sınıf tahmini, kalibre
  güven ve yıldız grubu.
- Yıldız, 3 sınıf tahmininden türetilmiyor.

## 18. Kalibrasyon ve belirsizlik sonuçları

**Kök neden:**

- G09.2'deki izotonik eşleme, düşük olasılık bölgesinde 0'a oturuyordu.
- Sonuç olarak validation tahminlerinin %0,17'si tam 0 "güvenilirlik" alıyordu.

**Yöntem ve kapsam:**

- Fit dev ayrımında, seçim validation'da yapıldı; orijinal test etiketleri kullanılmadı.
- Kanıt: `g23_kalibrasyon.json`.

| Yöntem (validation) | ECE | Brier | NLL | Karar değişimi |
|---|---:|---:|---:|---:|
| Kalibrasyonsuz softmax | 0,0258 | 0,1210 | 0,2369 | — |
| **Sıcaklık, T = 1,149** | **0,0181** | **0,1188** | **0,2313** | **%0** |
| Vektör ölçekleme (reddedildi) | 0,0105 | 0,1030 | 0,2030 | %3,27 |

**Güven düzeyleri (validation):**

| Düzey | Tahminlerin payı | Doğruluk |
|---|---:|---:|
| Yüksek | %70,9 | %98,6 |
| Orta | %14,6 | %91,6 |
| Düşük | %14,6 | %61,6 |

**Notlar:**

- Belirsizlik, normalize entropi ile ayrıca gösteriliyor.
- Kalibrasyon dosyası modelin SHA-256 özetine bağlı; eşleşmezse kalibrasyon kullanılmıyor.
- **Karşılanmayan:** ECE kuralı (§4). 0,6–0,8 güven aralığında model 10–15 puan aşırı güvenli.
- 5 yıldız olasılıkları kalibre edilmedi (en olası yıldız ECE 0,071).

## 19. Gerçek model davranış testleri

**Kapsam:**

- Değerlendirilen sistem: T02 + kalibrasyon + girdi kapısı.
- Setler: v1 (G16 seti, 80 madde) ve v2 (48 madde). İkisi de sentetiktir ve yapay zekâ desteğiyle tek kaynaktan
  yazılmıştır.
- Ölçütler sonuçlardan önce commit edildi (`b49d5c6`).
- Kanıt: [g24_saglamlik.md](g24_saglamlik.md), `g24_saglamlik.json`.

| Ölçüt | Sonuç | Durum |
|---|---|---|
| R-V1 (v1 regresyonu) | 67/80 (önce 70/80) | Karşılanmadı (girdi kapısı etkisi) |
| R-MFT | %96,9 | ✓ |
| R-GATE | 3/3 | ✓ |
| R-INV (katlama, küçük harf, noktalama, harf uzatma) | En kötü %3,2 | ✓ |
| R-DIR | 0/30 ihlal | ✓ |
| R-DET | Belirlenimci | ✓ |
| R-EXP | %96,4 | ✓ |

**Zayıf noktalar:**

- İroni.
- "ne … ne …" olumsuzlaması.
- Türkçe karakter katlamaya duyarlılık (1 madde).
- Olumlu yoruma eklenen tek bir olumsuz cümle, 15 maddenin 9'unda etiketi değiştirdi.

## 20. Açıklanabilir yapay zekâ durumu

- **Yöntem:** Kelime çıkarma (occlusion) duyarlılığı.
- **Kalibrasyonla tutarlılık:** Açıklama artık arayüzde gösterilen kalibre olasılıklarla hesaplanıyor.
- **Sadakat sınaması (R-EXP):** En etkili iki kelimenin silinmesi olasılığı ortalama 0,318 düşürdü. Rastgele iki
  kelimenin silinmesi ise 0,063 düşürdü.
- **Kullanılmayan yöntem:** Dikkat ağırlıkları açıklama olarak kullanılmadı.
- **Arayüz uyarısı:** "Duyarlılık ölçüsüdür, nedensel açıklama değildir."
- **Doğrulanmayan:** İnsan yorumuyla uyum.

## 21. Müşteri deneyimi analitiği iyileştirmeleri

- **İfadeler:** "Memnun müşteri payı" yerine "4–5 yıldızlı yorumların oranı" kullanılıyor. Tüm yüzdeler yorum
  düzeyindedir.
- **Uydurulmayan veriler:** Müşteri, tarih ve kategori meta verisi uydurulmadı.
- **Güven aralıkları:** Ürün karşılaştırmasında 1–2★ oranları için Wilson %95 GA gösteriliyor.
- **Konu keşfi:**
  - 8 konuluk anahtar kelime sözlüğü kullanılıyor.
  - Her konunun 1–2★ ve 4–5★ yorumlardaki geçme oranı gösteriliyor.
  - Arayüzde "doğrulanmamış anahtar kelime sezgisi" olarak etiketleniyor; denetimli bir ABSA modeli değildir.
- **Puan–metin çelişkisi:** Tekil ve toplu analizde "Uyumlu / Uyumsuz / Ters yön" olarak işaretleniyor.

## 22. Web uygulaması sayfa bazlı değişiklikleri

| Sayfa | Değişiklik |
|---|---|
| Genel Bakış | KPI yeniden adlandırıldı. Hafif yedek model etkinken BERTurk metrikleri gizlenip uyarı gösteriliyor |
| Akıllı Yorum Analizi | Kalibre güven ve düzeyin validation doğruluğu, entropi. İsteğe bağlı gerçek yıldız ile çelişki uyarısı. Girdi kapısı. **Deneysel 1–5 yıldız tahmini** (varsayılan kapalı) |
| Toplu Yorum Analizi | Girdi durumu, dosya içi yineleme, puan sütunu tahmini ve uyum. Filtreler (tahmin, güven, girdi durumu, yineleme, uyumsuzluk) ve metin araması. Geçersiz ve desteklenmeyen sayıları |
| Ürün Analitiği | Wilson GA tablosu, doğrulanmamış konu keşfi |
| Model Laboratuvarı | "Geliştirme bulguları (G17–G23)" sekmesi: K2, kalibrasyon, etiket kalitesi, adaylar, tohum tablosu, 5 yıldız tablosu |
| Sistem ve Güvenilirlik | Kalibrasyon tabanlı güvenilirlik, güven/kalibrasyon kimliği, deneysel yıldız modeli bilgisi, insan inceleme aracı |
| Tümü | `use_container_width` yerine `width="stretch"`; mobilde kenar çubuğu otomatik |

## 23. Mobil ve tablet doğrulaması

**Kapsam:**

- Genişlikler: 1440 / 1024 / 768 / 390 px.
- 6 sayfa, gerçek tarayıcı (Edge, başsız mod).
- Kanıt: `reports/metrics/g28_gorunum_denetimi.json`; ekranlar `.tmp/g28/ekran/` (Git dışı).

**Sonuç:**

- Sayfa düzeyinde yatay taşma: 0.
- Hata kutusu: 0.
- Mobilde kenar çubuğu kapalı başlıyor.
- Model laboratuvarında 390 px'te sekme çubuğu ve tablolar kendi içinde yatay kaydırılıyor (sayfa taşmıyor).

## 24. Yeni ekran görüntüsü dosyaları

Konum: `reports/figures/uygulama/`. Üretim: `scripts/capture_screenshots.py`.

- **Güncellenen:** 01–14.
- **Yeni:** `04b_yorum_analizi_yildiz_deneysel.png` ve `11b_model_laboratuvari_gelistirme.png`.
- **Uçtan uca denetimler:** Tüm sayfalarda 0 hata kutusu. İndirilen CSV 30 satır.

## 25. Model ve artefakt güvenilirliği

- **Dondurulmuş T02:** `final_model_registry.json` içindeki SHA-256 ile her yüklemede doğrulanıyor. Doğrulama
  hiçbir koşulda kapatılmıyor.
- **Yerel model kaydı (`sentimenttr.model_registry`):**
  - Açık `--trust` onayı istiyor.
  - Yalnızca safetensors kabul ediyor; pickle/joblib reddediliyor.
  - Bölme parmak izini ve "teste erişilmedi" koşulunu denetliyor.
  - Ayrılmış kimlikleri reddediyor.
  - Kurcalamayı yakalıyor.
  - Bu davranışlar testlerle doğrulandı (`tests/test_g23_g27.py`).
- **Yıldız modeli:** Yalnızca `multitask.safetensors` yükleniyor ve SHA-256 değeri `9d88590c…1b90` kayıtta
  sabitlenmiş durumda. Eşleşmezse ya da gösterim ölçütü geçilmemişse model yüklenmiyor (testli).
- **Yükleme sırası:** `SENTIMENTTR_MODEL` ile seçilen yerel kayıt → dondurulmuş T02 → G091-010 hafif yedek. Yedek
  model etkinken BERTurk metrikleri gösterilmiyor.

## 26. Temiz ortam kurulum sonucu

**Kurulum:**

- Konum: `.tmp/temiz_ortam` (D:), sıfırdan oluşturulan venv.
- Kurulanlar: `requirements.txt` + semantic + düzenlenemez paket kurulumu, ardından `-e`.
- `pip check` temiz çıktı; kalibrasyon kaynağı paketle birlikte geldi.
- Kanıt: `reports/metrics/g27_temiz_kurulum.json`.

**pytest sonucu:** 204 geçti, 2 başarısız (o tarihte toplam 206 test vardı).

- Başarısız iki test geliştirme ortamının kimliğini denetler (yorumlayıcının proje `.venv`'i olması ve `sentimenttr`
  Jupyter çekirdeği).
- Ayrı bir ortamda tasarım gereği başarısız olurlar; testler zayıflatılmadı.

**Kapsanmayanlar:**

- Yeni bir klondan veri ve model yeniden üretimi.
- Başka bir makine veya işletim sistemi.

## 27. Notebook çalıştırma sonuçları

Kanıt: `reports/metrics/g27_defter_calistirma.json`. Depodaki defterler çıktısız saklanıyor.

| Defter | Sonuç | Süre |
|---|---|---|
| 01 | Hatasız | 37,1 sn |
| 02 | Hatasız | 3,6 sn |
| 04 | Hatasız | 3,4 sn |
| 03 (Colab GPU eğitimi) | Yerelde çalıştırılmadı | — |

## 28. Otomatik testlerin önceki ve sonraki durumu

| Zaman | Toplanan test | Sonuç |
|---|---:|---|
| `v1.0-g15` (G17 öncesi) | 162 | — (bu çalışmada yeniden koşturulmadı) |
| Şimdi | **216** | **216 geçti**, 0 atlandı, 18,7 sn |

**Eklenen test dosyaları:**

- `test_g23_g27.py` (38 test).
- `test_star_model.py` (9 test).
- `test_human_review.py`.
- `test_app.py` içinde yeni akışlar.

**Kalan uyarılar:** 3 adet, hepsi üçüncü taraf `zmq` Proactor uyarısı. Nedeni anlaşıldı ve bastırılmadı.

## 29. Uçtan uca test sonuçları

**Streamlit AppTest:** Her sayfa hatasız çiziliyor. Şu akışlar doğrulandı:

- giriş noktası;
- tekil analiz;
- boş girdi;
- toplu demo CSV;
- deneysel yıldız akışı: varsayılan kapalı, açıldığında "kalibre edilmemiştir" notu ve verilen puan gösteriliyor.

**Gerçek tarayıcı (`scripts/capture_screenshots.py`):**

- Tekil analiz: olumlu, olumsuz ve karışık örnekler; deneysel yıldız örneği 4★ (beklenen 4,33).
- Toplu analiz (demo CSV):
  - 29 analiz edilen satır;
  - %27,6 Olumsuz;
  - 9 düşük güvenli tahmin;
  - 26 karşılaştırılabilir satırın 5'inde puan–metin uyumsuzluğu (1'i ters yönde).
- Filtre ve CSV indirme çalışıyor.
- 1024 px'te taşma yok.

## 30. Performans ve kaynak tüketimi

**Kapsam:**

- CPU: i9-13900H, 8 iş parçacığı.
- Eşzamanlı yük yok.
- Kanıt: `reports/metrics/g28_performans.json`.

| Ölçüm | Değer | Bütçe |
|---|---|---|
| Model yükleme | 3,96 sn | — |
| Süreç belleği (yükleme sonrası) | 410 MB | ≤ 1,5 GB |
| Tek yorum (n = 144) | Ortanca 21,0 ms, p95 26,9 ms | ≤ 60 ms ✓ |
| Toplu işlem | 45,8 yorum/sn | — |
| Açıklama | Ortanca 120 ms | — |
| Deneysel yıldız modeli | +377 MB, 25,2 ms | — |
| İki model birlikte | ≈ 1,2 GB | ≤ 1,5 GB ✓ |

**Eğitim süreleri (CPU):**

| Koşu | Süre |
|---|---|
| R43 | 283 dk |
| MT | 280 dk |
| R44 | 250 dk |

## 31. Güvenlik ve gizlilik

**Yapılmayanlar:**

- Push yapılmadı; uzak depo oluşturulmadı.
- Dış servis veya ücretli API kullanılmadı.
- Büyük dış veri veya model indirilmedi.
- Kimlik bilgisi ifşa edilmedi.

**Git'e alınmayanlar:**

- Ham yorumlar.
- Veritabanı.
- Satır düzeyi tahminler.
- Model ağırlıkları.
- İnsan inceleme kuyruğu.

**Taramalar:**

- İzlenen en büyük dosya ≈ 0,46 MB.
- db, parquet, joblib, pkl, safetensors, npy, zip veya env dosyası izlenmiyor.
- Gizli anahtar veya e-posta bulunmadı.

**Diğer önlemler:**

- Günlüklere yorum metni yazılmıyor.
- CSV dışa aktarımında formül enjeksiyonu nötrleştiriliyor (testli).
- Davranış test setleri sentetik.
- PII maskeleme sezgiseldir; tam anonimleştirmeyi garanti etmez.

## 32. Değiştirilen önemli dosyalar

| Alan | Dosyalar |
|---|---|
| Yeni modüller | `src/sentimenttr/human_review.py`, `label_quality.py`, `calibration.py`, `input_quality.py`, `model_registry.py`, `robustness.py`, `model_development.py`, `finetune.py`, `k2_comparison.py`, `star_model.py` |
| Kaynaklar | `src/sentimenttr/resources/calibration_G092-T02.json`, `star_model_G21-MT.json` |
| Uygulama ve çıkarım | `app/services.py`, `state.py`, `charts.py`, `ui.py`, `main.py`, `review_main.py`, `views/*.py`; `inference.py`, `explain.py`, `transformer_integration.py`, `error_analysis.py` |
| Betikler | `scripts/run_notebooks.py`, `check_viewports.py`, `measure_performance.py`, `capture_screenshots.py` |
| Testler | `tests/test_g23_g27.py`, `test_star_model.py`, `test_human_review.py`, `test_app.py` |
| Belgeler | `docs/g17_deney_protokolu.md`, `g17_g29_ilerleme.md`, `g19_g28_iyilestirmeler.md`, `g24_saglamlik.md`, `k2_kelime_karakter.md`, `veri_sozlugu.md`, `uygulama.md`, `README.md`, bu rapor |
| Metrikler | `reports/metrics/k2_*`, `g19_*`, `g21_*`, `g23_*`, `g24_*`, `g27_*`, `g28_*` |

## 33. Local Git commit listesi

Dal: `g17-iyilestirme`. Tümü yereldir.

| Commit | İçerik |
|---|---|
| `b0351f3` | G17–G18: protokol, K2, veri sözlüğü, cihazdan bağımsız ince ayar |
| `ee41f09` | G19–G27: inceleme aracı, etiket kalitesi, kalibrasyon, girdi kapısı, kayıt, uygulama |
| `b49d5c6` | G24 ön kayıt |
| `c5a5c8f` | G24 sonuçları |
| `0d165f1` | G27–G28 betikleri, ekran görüntüleri |
| `ef10bed` | G29 belgeleri |
| `b096f70` | G22 klasik 5 yıldız tabanları |
| `a6ea7c4` | G20 izleme karşılaştırılabilirliği |
| `36e3d95` | G21–G22 tohumlar, ENS/MT, deneysel yıldız tahmini |
| `489313a` | G22 yıldız metrikleri için bootstrap GA |
| (bu commit) | G29 sonuç raporu |

## 34. Kalan gerçek sorunlar

**Modelleme:**

1. Nötr sınıfı zayıf: validation F1 ≈ 0,39, orijinal test 0,362. Hiçbir müdahale bunu anlamlı biçimde iyileştirmedi.
2. Validation 75'ten fazla yapılandırmada kullanıldı. Dokunulmamış bir test kümesi yok, bu yüzden yeni sonuçların
   tamamı iyimser olabilir.
3. Kalibrasyon ECE kuralı karşılanmadı; 0,6–0,8 aralığında aşırı güven var.
4. İroni, "ne … ne …" yapısı ve karşıt cümle eklenmesine duyarlılık sürüyor.

**İnsan incelemesi ve veri:**

5. K1 / R15 insan incelemesi yapılmadı.
6. Etiketler yıldızdan türetiliyor. Gerçek gürültü oranı bilinmiyor.

**Yıldız modeli:**

7. 2★ ve 4★ tahminleri zayıf; olasılıklar kalibre değil.
8. Ağırlıklar Git dışında olduğundan yeni bir klonda yıldız seçeneği görünmez. Bu tasarım gereğidir; seçenek
   sessizce gizlenir.

**Diğer:**

9. G21-LS ve G21-LA çalıştırılmadı.
10. Dosya yükleyici metinleri İngilizce (Streamlit sınırlaması).

## 35. Benim yapmam gereken manuel işlemler

**Gerekli:**

1. **K1 insan incelemesi (1,5–2 saat):**
   - `start_insan_inceleme.bat` → http://localhost:8502.
   - Ardından `.\.venv\Scripts\python.exe -m sentimenttr.human_review --summary`.

**Sizin kararınız (yapılmadı):**

2. **Lisans seçimi.** Yerine karar verilmedi.
3. **GitHub:**
   - uzak depo oluşturma ve push;
   - model ağırlıklarını yayımlayıp yayımlamama.
4. **İsteğe bağlı GPU koşuları (Colab):**
   - G21-LS ve G21-LA;
   - komut: `python -m sentimenttr.finetune --run-id G21-LS --loss label_smoothing`;
   - iş akışı [g19_g28_iyilestirmeler.md §8](g19_g28_iyilestirmeler.md) ve [transformer_colab.md](transformer_colab.md)
     içinde.
5. **Dal birleştirme:** `g17-iyilestirme` dalını `main`'e birleştirme kararı.

## 36. Akademik rapora geçilebilir mi?

**Kısmen evet.** Hazır olanlar:

- teknik sonuçlar;
- K2;
- tohum analizi;
- kalibrasyon;
- davranış testleri.

Hepsinin kanıt dosyaları mevcut. Ancak R15 (elle inceleme) zorunlu gereksinimdir ve eksiktir. Ayrıca M6/R7 sapma
tablosu rapora eklenmelidir. Bu iki konu kapanmadan rapor tamam sayılmamalı.

Önerilen sıra: K1 etiketleme → özet komutu → rapor yazımı.

## 37. GitHub yayın hazırlığı

**Teknik olarak hazır:**

- Git'te büyük, gizli veya ham veri dosyası yok.
- README güncel.
- Testler yeşil.
- Ekran görüntüleri güncel.

**Eksikler:**

- Lisans (sizin kararınız).
- Uzak depo ve push (yapılmadı).
- Model ağırlıkları için dağıtım kararı. Yeni bir klon, veri ve model olmadan yalnızca test ve belgelerle gelir;
  uygulamanın modelle çalışması için yerel yeniden üretim veya ağırlık paylaşımı gerekir.

## 38. Nihai bilimsel ve teknik değerlendirme

**Bilimsel:**

- T02'nin validation başarısı tohumlara göre kararlı (ss 0,0047). Denenen ucuz müdahaleler (ofset, topluluk, çok
  görevli eğitim) ölçülebilir bir kazanç sağlamadı: hepsinin farkı +0,003 civarında ve GA'ları sıfırı içeriyor.
- Kalan hata ağırlıkla Nötr sınırında. Bu sınır yıldızdan türetilen etiketlerin doğasından kaynaklanıyor:
  - 3★ yorumların yaklaşık dörtte biri şüpheli;
  - 2★ ve 4★ yorumlar en belirsizleri.
- Daha büyük kazanç muhtemelen model mimarisinden değil, insan doğrulamalı etiketlerden ve dokunulmamış bir
  değerlendirme kümesinden gelecektir.

**Teknik:**

- Uygulama artık yanıltıcı çıktıları engelliyor:
  - %0 güven gösterilmiyor;
  - anlamsız girdiye yüksek güven verilmiyor;
  - yedek model etkinken BERTurk metrikleri gösterilmiyor.
- Belirsizliği dürüst gösteriyor.
- Artefaktları hash ile doğruluyor.
- Yıldız tahmini, gerçek bir ikinci başlıkla ve sınırları açıkça yazılarak deneysel özellik olarak sunuluyor.

### Nihai metrik tablosu

| Metrik | Orijinal temel | Yeni karşılaştırılabilir temel | En iyi yeni aday | Değerlendirme kümesi | Mutlak iyileşme | İstatistiksel belirsizlik | Hedef karşılandı mı? |
|---|---|---|---|---|---|---|---|
| Macro-F1 (3 sınıf) | T02 0,6922 | 3 tohum ort. 0,6893 ± 0,0047 | G21-MT 0,6950 | validation | +0,0028 (T02'ye göre) | GA [−0,0064; +0,0112] | Hayır (eşik 0,7022 ve GA sıfırı dışlamalı) |
| Olumsuz F1 | 0,7194 | 0,7182 ± 0,0106 | G21-MT 0,7199 | validation | +0,0005 | GA [−0,0117; +0,0132] | Gerileme yok ✓ |
| Nötr F1 | 0,3905 | 0,3857 ± 0,0042 | G21-MT 0,4004 | validation | +0,0099 | GA [−0,0098; +0,0291] | Anlamlı değil |
| Olumlu F1 | 0,9667 | 0,9639 ± 0,0029 | G21-MT 0,9647 | validation | −0,0020 | GA [−0,0034; −0,0007] | **Küçük gerileme** (eşik 0,01 içinde) |
| Dengeli doğruluk | 0,7065 | 0,7128 ± 0,0062 | G21-MT 0,7195 | validation | +0,0130 | Tohum ss 0,0062 | Gerileme yok ✓ |
| Macro-F1 (orijinal test) | T02 0,6773 | — | (yeni aday testte değerlendirilmedi) | orijinal test | — | GA [0,6586; 0,6953] | — |
| ECE (kalibrasyon) | 0,0258 (softmax) | — | Sıcaklık 0,0181 | validation | −0,0077 | — | Kural (≤ 0,0121) **karşılanmadı** |
| NLL | 0,2369 | — | Sıcaklık 0,2313 | validation | −0,0056 | — | İyileşti ✓ |
| Sıfır güvenilirlik payı | %0,17 | — | %0 | validation | −0,17 yp | — | ✓ |
| 5 yıldız QWK | Hep 5★: 0 | TF-IDF + LR 0,619 | G21-MT 0,775 | validation | +0,156 (LR'ye göre) | GA [0,762; 0,787] | ✓ (≥ 0,60) |
| 1★ F1 | 0 | 0,530 | 0,651 | validation | +0,121 | GA [0,618; 0,683] | ✓ (≥ 0,50) |
| 5★ F1 | 0,878 | 0,831 | 0,900 | validation | +0,069 | GA [0,896; 0,905] | ✓ (≥ 0,50) |
| Davranış v1 uyumu | 70/80 | — | 67/80 | sentetik v1 | −3 | — | **Hayır** (girdi kapısı) |
| Davranış v2 MFT | — | — | %96,9 | sentetik v2 | — | n = 32 | ✓ (≥ %85) |
| Tek yorum gecikmesi | 28,5 ms (G15) | — | 21,0 ms | yerel CPU | −7,5 ms | p95 26,9 ms | ✓ (≤ 60 ms) |
| Bellek | ≈ 0,8–0,9 GB | — | 0,41 GB (+0,38 GB yıldız) | yerel CPU | — | — | ✓ (≤ 1,5 GB) |
| Testler | 162 | — | 216 geçti | — | +54 | — | ✓ |

### Başlatma ve konumlar

| Ne | Nasıl / nerede |
|---|---|
| Uygulama | `start_sentimenttr.bat` veya `.\.venv\Scripts\python.exe -m streamlit run src\sentimenttr\app\main.py` → http://localhost:8501 |
| İnsan inceleme arayüzü | `start_insan_inceleme.bat` → http://localhost:8502 (`src/sentimenttr/app/review_main.py`) |
| Colab / GPU iş akışı | [transformer_colab.md](transformer_colab.md), `notebooks/03_berturk_gpu_egitimi.ipynb`, [g19_g28_iyilestirmeler.md §8](g19_g28_iyilestirmeler.md) (`python -m sentimenttr.finetune …`) |
| Deneysel yıldız tahmini | Akıllı Yorum Analizi → "Deneysel: 1–5 yıldız tahmini de göster" |
