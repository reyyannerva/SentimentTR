# G30–G36 Sonuç Raporu: İleri Araştırma, Model Optimizasyonu ve Akademik Tamamlama

| | |
|---|---|
| **Dal** | `g17-iyilestirme` |
| **Kontrol noktası** | `v1.1-g29` |
| **Rapor tarihi** | 2026-12-13 |
| **Kalıcı durum listesi** | g30_g36_kontrol_listesi.md (geliştirme kaydı, yayımlanmadı) |

> **Dürüstlük notu:** Bu aşamada **hiçbir yeni GPU eğitimi yapılmamıştır**. Colab defteri ve eğitim paketi hazırlandı, yerelde küçük bir rastgele model ve CPU ile uçtan uca duman testinden geçirildi. A–J ailelerine ait gerçek metrik yoktur. Yayındaki model **G092-T02** olarak kalmıştır.

## 1. Genel Yönetici Özeti

Ne yapıldı:

- Mevcut Trendyol veri kümesi korundu. Ham veri, yıldız değerleri, etiket eşlemesi ve donmuş değerlendirme artefaktları değişmedi.
- Kalibrasyon ölçüldü ve **T02'nin temel sınırlarının ne olduğu** tanılandı. Bu tanıya dayanan deney protokolü, deneyler koşulmadan **önce** yazıldı.
- 30 aday ve 6 çalıştırma profilini kapsayan GPU deney çerçevesi kuruldu. Bu çerçeve, devam ettirilebilir ve imzalı kontrol noktaları kullanan bir Colab defterine bağlandı.

Önemli bulgular:

- **Nötr sınıfının sınırı büyük ölçüde etiket çelişkisinden geliyor.** Aynı metin, farklı kayıtlarda farklı yıldızlarla görülüyor.
  - Nötr kayıtların %9'u çelişkili gruplarda yer alıyor.
  - Yalnız metne bakan bir model validation kümesinde en az 101 hatayı önleyemez.
- T02'nin ham ECE değeri **0.026** (zaten iyi). Sıcaklık ölçekleme bu değeri 0.018'e indiriyor ve Macro-F1'i değiştirmiyor.

## 2. Başlangıç Durumu Doğrulaması

- Dal `g17-iyilestirme`, HEAD `28b8320`. Çalışma ağacı temizdi.
- T02 ve G21 artefaktları yerindeydi.
- Ayrım parmak izi `4aa0b26a…7aaa`, dışa aktarım SHA'sı `275733f3…8161`.
- Bölümler: fit 66.968, dev 7.441, validation 15.949, test 15.946.
- Geri dönüş etiketi `v1.1-g29` oluşturuldu.

## 3. Korunan Kalite Taban Çizgisi

G092-T02 (BERTurk cased, ağırlıklı CE, p=0,5):

| Küme | Macro-F1 | Doğruluk |
|---|---|---|
| Validation | 0,6922 | — |
| Özgün test (bir kez, donmuş) | 0,6773 | 0,9183 |

G21 sonuçları:

| Deney | Validation Macro-F1 |
|---|---|
| R43 | 0,6918 |
| R44 | 0,6838 |
| MT | 0,6950 |
| Tohum ortalaması | 0,6893 ± 0,0047 |

## 4. R7 / M6 Çelişkili Kayıt Analizi

Kod: `src/sentimenttr/conflict_analysis.py`. Kanıt: `reports/metrics/g30_celiskili_kayitlar.json` ve [r7_m6_celiskili_kayitlar.md](r7_m6_celiskili_kayitlar.md).

Gruplar:

- 106.304 kayıt, 95.365 metin grubu. Bunların 2.726'sında birden fazla kayıt var.
- Hiçbir grup bölümler arasına yayılmıyor. Sızıntı yok.

Çelişkiler:

- Yıldız çelişkisi: 987 grup / 8.616 kayıt.
- Duygu çelişkisi: 310 grup / 4.524 kayıt.
- Sınıf bazında çelişki oranı: Olumsuz %1,9 · Nötr **%9,0** · Olumlu %4,1.

Etkileri:

- T02'nin Macro-F1 değeri çelişkili kayıtlarda 0,536, diğerlerinde 0,694.
- Çelişkili kayıtların atılması, test kümesindeki Nötr kayıtların %12,2'sini yok ederdi. Bu nedenle **kayıt atılmadı**. Bu işlem metrik şişirme olurdu.

## 5. K2 Doğrulaması

Dokuz donmuş G08 artefaktının SHA-256 değerleri kayıtlarla eşleşti. Doğrulama sırasında test kümesi yeniden okunmadı.

## 6. K1 / R15 İnsan İncelemesi

- Araç doğrulandı: kör görünüm, kilitli ikinci aşama, atomik kayıt ve kaldığı yerden devam çalışıyor.
- Yönerge yazıldı: [insan_inceleme_yonergesi.md](insan_inceleme_yonergesi.md).
- **İnsan etiketi: 0/60.** R15 tamamlanmadı; sizin eyleminizi bekliyor.

## 7. R1–R17 Gereksinim Kanıt Matrisi

Bkz. gereksinim_kanit_matrisi.md (geliştirme kaydı, yayımlanmadı).

- Özgün öneri belgesi depoda bulunamadı. Bu yüzden öneriyle bire bir karşılaştırma **BLOKE**.
- Durumu eksik olan gereksinimler:

  | Gereksinim | Durum |
  |---|---|
  | R7 | Kısmi; sapma belgelendi |
  | R15 | Eksik |
  | R16, R17 | Kısmi |

## 8. Temiz Ortam Testleri

Kanıt: `reports/metrics/g30_temiz_ortam_testleri.json`.

| Ortam | Sonuç |
|---|---|
| Temiz ortam | `pip check` temiz; `-m "not devenv"` ile 279 test geçti |
| Geliştirme ortamı | 281 test geçti |

- İki `devenv` testi proje `.venv` yorumlayıcısını bilerek denetler. Temiz ortamdaki başarısızlıkları tasarım gereğidir.
- Bunların yerine taşınabilir bir eşdeğer test eklendi.
- Temiz ortam G27'den yeniden kullanıldı; sıfırdan kurulmadı.

## 9. Defter Yeniden Üretilebilirliği

- 01, 02 ve 04 numaralı defterler hatasız yeniden çalıştı.
- 03 ve 05 GPU defteri. Çalıştırıldıklarına dair kanıt yok ve çalıştırıldıkları iddia edilmiyor.

## 10. G31 Literatür İncelemesi

Bkz. [literatur_incelemesi.md](literatur_incelemesi.md) ve `reports/metrics/g31_literatur_karsilastirma.csv` (21 kayıt).

- Her kaydın doğrulama düzeyi belirtildi.
- Tam metinler açılmadı.
- Kullandığımız alpsencerzdemir veri kümesini birebir kullanan, hakemli ve doğrulanmış bir çalışma bulunamadı. Bu yüzden doğrudan bir "SOTA" karşılaştırması yapılamaz.

## 11. G32 Kök Neden Analizi

Bkz. [g32_kok_neden_analizi.md](g32_kok_neden_analizi.md) ve `reports/metrics/g32_tani.json`.

Bulgular:

- Kesme sorunu yok: 72 tokende metinlerin %0,7'si kesiliyor, 128 tokende %0.
- Kısa metinlerde F1 0,661; zıtlık bağlacı içeren metinlerde F1 0,649.
- Nötr metinlerin %33,9'u bir zıtlık sözcüğü içeriyor.
- Monitör ile validation arasındaki fark 0,11–0,15.

Belirleyici etkenler: etiket çelişkisi ve Nötr sınıfının doğasında olan belirsizlik.

## 12. G33 Bilimsel Protokol

Bkz. [g33_deney_protokolu.md](g33_deney_protokolu.md).

Yükseltme ölçütleri (8 adet):

- Macro-F1 kazancı.
- Hiçbir sınıfta düşüş olmaması.
- Dengeli doğruluk.
- Grup bootstrap + Holm düzeltmesi.
- Dev tutarlılığı.
- ECE ≤ 0,05.
- Gecikme.
- Model boyutu.

Kurallar:

- Ölçülmemiş her ölçüt adayı uygun dışı bırakır.
- Seçim **yalnız validation ve dev** üzerinden yapılır. Özgün test kullanılmaz.

## 13. G34 Deney Aileleri A–J

Bkz. [g34_deney_envanteri.md](g34_deney_envanteri.md).

| Aile | Kapsam |
|---|---|
| A01 | Referans |
| B | Kayıplar: focal, CB, BS, LA, GCE, düzgünleştirme |
| C | Örnekleme |
| D | Çok görevli / hiyerarşik |
| E | Omurga: 128k, ELECTRA, XLM-R |
| F | LLRD / dondurma |
| G | CORAL |
| I | Gürültü sinyalleri |
| J | Kombinasyonlar |

- Durum: **UYGULANDI-ÇALIŞTIRILMADI**.
- Gerekçeli olarak reddedilen yöntemler `REJECTED` listesinde.

## 14. G35 Colab Defteri

| | |
|---|---|
| Yol | `notebooks/05_ileri_model_optimizasyonu_colab.ipynb` |
| Bölüm sayısı | 15 |
| Çıktı | Yok |
| GPU koruması | Var |
| Drive | `DRIVE_KULLAN = False` (varsayılan) |
| Profil | `PROFIL = "SMOKE_TEST"` (varsayılan) |

## 15. Colab Eğitim Paketi

| | |
|---|---|
| Yol | `data/export/sentimenttr_g35_colab_paketi.zip` (Git dışı) |
| SHA-256 | `5c679a52b2d2ce262a5ddcbffa88c5681530cfc96a971adc88e9d5a2e905ec50` |
| Boyut | 4.397.655 bayt |

Gizlilik denetimi **GEÇTİ**:

- Test bölümü pakete dahil değil.
- Yasak sütun yok.
- E-posta, kullanıcı yolu ve gizli anahtar yok.

## 16. Yerel Duman Testi

Kanıt: `reports/metrics/g35_duman_testi.json`. Toplam süre 56,9 sn. Doğrulananlar:

- Kesintiden sonra devam ettirme: logit farkı 0,0.
- Tamamlanmış koşuların atlanması.
- Uyumsuz yapılandırmanın reddedilmesi.
- CPU ile eğitimin reddedilmesi.
- 23/23 kod yolu.
- Dışa aktarma ve içe aktarma doğrulaması.

## 17. Kontrol Noktası ve Kaldığı Yerden Devam

- Atomik `latest.tmp` → `latest` geçişi ve `COMPLETE` işareti.
- Yapılandırma imzası uyuşmazsa `IncompatibleCheckpoint` hatası verilir.
- Bütçe dolarsa koşu temiz biçimde durur (`BUTCE_DK`).

## 18. Kalibrasyon

Tüm yöntemler dev üzerinde uyarlandı, validation üzerinde ölçüldü.

| Model / yöntem | ECE | Macro-F1 etkisi |
|---|---|---|
| T02 ham | 0,0258 | — |
| T02 sıcaklık (T = 1,149) | 0,0181 | Değişmez |
| T02 vektör | 0,0105 | 0,656'ya düşer |
| T02 izotonik | 0,0064 | 0,624'e düşer |

**Öneri:** Yalnız sıcaklık ölçekleme. Model güveni, müşteri memnuniyeti olarak sunulmaz.

## 19. Sonradan Logit Ayarı

- T02 için seçilen τ = 0,1. Fark −0,003, CI [−0,006; 0]. Kazanç yok.
- Diğer modellerde τ = 0.

## 20. Sağlamlık (Alt Gruplar)

- Emoji içeren Nötr kayıtlarda F1 0,105. Ancak n = 22; istatistiksel güç yok.
- UNK token oranı %2,3. Emoji içeren kayıtların oranı %8,2.

## 21. Açıklanabilirlik

- Mevcut G-aşaması açıklama araçları korundu.
- Dikkat ağırlıkları tek başına nedensellik kanıtı olarak sunulmaz.

## 22. Yüksek Güvenli Hatalar

- T02 ham çıktılarında güveni ≥ 0,95 olan 231 hata var; bunların 156'sı Nötr.
- Bu hatalar çoğunlukla çelişkili veya kalıp ifadeli kayıtlardan oluşuyor.

## 23. Aday Seçim Mekanizması

- `selection.select` hiçbir aday ölçütleri geçmezse `keep_deployed_T02` döndürür.
- Kopyalama tohumu gerekir.
- Uçtan uca test sentetik koşularla yapıldı.

## 24. Sonuç İçe Aktarma

- `research/result_import.py`: yol geçişi koruması, SHA kontrolü, metriklerin yerel etiketlerle yeniden hesaplanması, topluluk modelleri.
- Çıktı: `reports/metrics/g36_colab_sonuclari.json`. Henüz yok; Colab koşusundan sonra oluşacak.

## 25. G36 Uygulama Entegrasyonu

- **BLOKE.** Eğitilmiş ve doğrulanmış bir aday yok.
- T02 yayında kalıyor.

## 26. Testler

| Kapsam | Sonuç |
|---|---|
| Geliştirme ortamı, tüm testler | 281 geçti |
| `test_research.py` | 57 test |
| `test_colab_notebook.py` | 7 test |

Testlerdeki 3 uyarı açıklandı: biri sklearn MLP'nin küçük veri duman testinden, diğerleri zmq Proactor döngüsünden geliyor. Hiçbir başarısız test silinmedi veya zayıflatılmadı.

## 27. Görseller

- `research/figures.py` Türkçe akademik grafikler üretir.
- Yıldız etiketleri "1 yıldız" biçimindedir (font uyarısı giderildi).
- Grafikler Colab sonuçlarından sonra üretilecek.

## 28. Akademik Kanıt Hazırlığı

Rapor için kullanılabilecek tablolar:

- Kalibrasyon.
- Çelişki analizi.
- Literatür.
- Gereksinim matrisi.
- G21 tohum sonuçları.

Word raporu ve sunum **yazılmadı**; talimat gereği bu aşamada beklenmiyordu.

## 29. Teslimatlar (§17)

| Teslimat | Durum |
|---|---|
| Kontrol listesi | ✓ |
| R7 analizi | ✓ |
| K1 yönergesi | ✓ |
| Gereksinim matrisi | ✓ (öneri BLOKE) |
| Temiz ortam kanıtı | ✓ |
| Literatür (md + csv) | ✓ |
| Kök neden | ✓ |
| Protokol | ✓ |
| Envanter | ✓ |
| Araştırma kodu | ✓ |
| Defter | ✓ |
| Paket + manifest | ✓ |
| Duman testi | ✓ |
| Kılavuz | ✓ |
| Testler | ✓ |
| Kalibrasyon / tanı | ✓ |
| İçe aktarma aracı | ✓ |
| G36 sonuç dosyası | ✗ (Colab bekleniyor) |

## 30. Gerekçeli Reddedilenler

- Veri değişikliği, dış veri ve sentetik veri.
- LLM ile yeniden etiketleme.
- Çelişkili kayıtların atılması.
- Validation veya test kümesinin dengelenmesi.
- Duygu için ince ayarlanmış dış checkpoint'lerin birincil aday olarak kullanılması.
- İzotonik / vektör kalibrasyonun yayına alınması (Macro-F1 kaybı).
- Yeni bir uzun CPU eğitimi.

## 31. Riskler

- Validation üzerinde çoklu karşılaştırma yapılıyor. Holm düzeltmesi ve dev tutarlılık ölçütü bu riski azaltır.
- Bağımsız bir test kümesi yok. Bu nedenle validation sonuçları test sonucu olarak sunulmayacak.
- Colab oturumu kesilebilir. Devam ettirme mekanizması mevcut.

## 32. Sınırlamalar

- İnsan etiketi yok.
- Literatür tam metinleri okunmadı.
- Özgün öneri belgesi yok.
- Kaynak tahminleri ölçülmedi.

## 33. Güvenlik ve Gizlilik

- Push, uzak depo oluşturma ve Drive yüklemesi yapılmadı.
- Paket taramasından geçti.
- Ham yorum metni commit edilmedi.

## 34. Git Durumu

- Yerel commit yapıldı (G30–G36). Push yapılmadı.
- `main`'e birleştirme yapılmadı.

## 35. Görev Durum Sınıflandırması

Bkz. g30_g36_kontrol_listesi.md (geliştirme kaydı, yayımlanmadı).

## 36. Kaynak Tahmini (ölçülmedi)

- T4'te adım başına ≈ 0,06–0,10 sn; tam deney başına ≈ 10–14 dk.
- `PRIORITY_EXPERIMENTS` profili ≈ 2,5–4 saat.
- Toplam GPU süresi ≈ 4–6 saat.
- Defterin benchmark hücresi bu tahminleri gerçek ölçümle güncelleyecek.

## 37. Colab Çalıştırma Adımları

Ayrıntılı kılavuz: [colab_calistirma_kilavuzu.md](colab_calistirma_kilavuzu.md).

1. Colab'da defteri açın ve çalışma zamanı olarak T4 GPU seçin.
2. Paketi yükleyin ve SHA değerinin `5c679a52…ec50` olduğunu doğrulayın.
3. Önce `SMOKE_TEST`, ardından `QUICK_PILOT` profilini çalıştırın.
4. `PRIORITY_EXPERIMENTS` profilini `BUTCE_DK = 170` ile çalıştırın.
5. Sonra `FULL_TRAINING`, en son `CONFIRMATION` profilini çalıştırın.
6. Sonuç ZIP'ini indirin ve yerelde şu komutla içe aktarın:

   ```
   python -m sentimenttr.research.result_import --zip <zip>
   ```

## 38. Kullanıcı Eylemleri

- Colab'da deneyleri çalıştırmak.
- K1 insan etiketlemesi (60 kayıt).
- Özgün öneri belgesini sağlamak.
- Lisans kararı.
- Literatürde kullanılacak sayıları PDF tam metinlerinden doğrulamak.
- Push ve birleştirme kararı.

## 39. Sonraki Aşama

- Colab sonuçları gelince içe aktarma, seçim ve G36 entegrasyon kararı.
- Ardından akademik rapor ve sunum.

## 40. Kesin Sonraki Adım

`notebooks/05_ileri_model_optimizasyonu_colab.ipynb` defterini Colab'da T4 GPU ile `SMOKE_TEST` profiliyle çalıştırın.
