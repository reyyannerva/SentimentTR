# G83 — Nihai web uygulaması, araştırma entegrasyonu ve canlı demo hazırlığı

**Tarih:** 14.12.2026 · **Dal:** `g17-iyilestirme` · **Kapsam:** yalnızca uygulama katmanı (görünümler, servisler,
tema); model, veri, etiket, bölme ve test kümesi değişmedi. Yeni eğitim yapılmadı.

## 1. Başlangıç durumunun doğrulanması

Bu bölümdeki her değer gerçek dosyadan okundu. Yalnızca dosyada bulunan değerler kullanıldı.

| İddia | Kaynak | Doğrulanan değer | Sonuç |
|---|---|---|---|
| 224 gerçek deney | `reports/final_evidence/tum_deneyler_envanteri.csv` (`sayılır`) | 240 satır, 224 sayılır, 16 sayılmaz | ✔ |
| Üretim modeli G092-T02 | `reports/metrics/final_model_registry.json`, uygulama kenar çubuğu | G092-T02 | ✔ |
| En iyi validation Macro-F1 M9 0,7004 | `reports/metrics/g71_g80_ozet.json` | 0,7004; T02 farkı +0,0067, %95 GA [−0,003; 0,016], p_holm 0,85 | ✔ (anlamlı değil) |
| T02 test Accuracy 0,9183 | `reports/metrics/final_test_evaluation.json` | 0,918349 | ✔ |
| T02 test Macro-F1 0,6773 | aynı dosya | 0,677277, GA [0,6586; 0,6953] | ✔ |
| Test ağırlıklı F1 / dengeli doğruluk | aynı dosya | 0,922069 / 0,694069 | ✔ (Genel Bakış'a eklendi) |
| A60 60/60 | `reports/final_evidence/g81_insan_dogrulamasi.json` | 60/60, yıldız↔insan %73,3 | ✔ |
| 16/16 korunan özet | `g80_korunan_hashler.json`, uygulamadaki yeniden hesaplama | 16/16 eşleşiyor | ✔ |
| 14/14 bütünlük | `scripts/g70_butunluk.py` | 14/14 | ✔ |
| 427 test | G82 sonu sayımı | G83 sonunda **436/436** geçti (9 yeni G83 testi) | Güncellendi |

`g71_g80_ozet.json` içindeki `gerçek_deney_sayısı = 213` G80 anlık görüntüsüdür. Bu dosya korunan bir artefakt olduğu
için değiştirilmedi. Uygulama deney sayısını artık bu sabit değerden değil, envanterden canlı olarak sayıyor.

## 2. Sayfa bazında değişiklikler

Tasarım dili, kurumsal renk paleti, altı sayfa ve gezinme korundu. `main.py` korunan dosya olduğu için değiştirilmedi.
Değişiklikler `views/*`, `services.py`, `state.py`, `ui.py` ve `charts.py` dosyalarındadır.

| Sayfa | Değişiklik |
|---|---|
| Genel Bakış | İş odaklı başlık eklendi. Başlığın hemen altına sayfa bağlantılı üç değer kartı geldi ("Şikâyetleri hızla bulun", "Toplu analiz ve rapor", "Ürünleri karşılaştırın"). Test KPI'ları Macro-F1 (GA ile), doğruluk, ağırlıklı F1 ve dengeli doğruluktur; her biri "bağımsız test kümesi" etiketi taşır. Sınıf bazında F1 değerleri gösterilir. Araştırma özeti dört KPI'dan oluşur: canlı deney sayısı, M9 (validation, anlamlı değil), G092-T02 ve A60 %73. Sayfanın sonunda "karar destek aracıdır" notu yer alır. |
| Akıllı Yorum Analizi | Hazır örneklere karışık, çekinceli, iki zor örnek (ironi ve ortalama değerlendirme) ve bir girdi denetimi örneği eklendi. Bazı örneklerin zayıflığı bilinçli olarak gösterdiği belirtildi. Olasılık çubuklarında etiket kırpılması giderildi. |
| Toplu Yorum Analizi | Dosya yükleyicinin metinleri Türkçeleştirildi ("Dosyayı buraya sürükleyip bırakın", "En fazla 5 MB · yalnızca CSV", "Dosya seç"). İşlevsel değişiklik yapılmadı. |
| Ürün Analitiği | Değişiklik gerekmedi. Gerçek tarayıcıda yeniden doğrulandı. |
| Model Laboratuvarı | Sekme sayısı 11'e çıktı ve sekmeler sığmadığında alt satıra geçiyor. Protokol açıklamasına "karar kuralı türleri" (ham argmax 0,692; dev ofsetli 0,694; kalibrasyon yalnız güveni değiştirir) eklendi. Yeni sekmeler: **Araştırma haritası ve envanter** ve **İnsan doğrulaması (G81)**. **Nihai seçim** sekmesine "neden hâlâ T02" gerekçesi, **Araştırma (G37–G82)** sekmesine G82 bölümü eklendi. |
| Sistem ve Güvenilirlik | Ölçülmüş kabul kaydı eklendi: testler, bütünlük, özetler ve tarayıcı. "Özetleri doğrula" düğmesi 16 korunan dosyayı canlı olarak yeniden özetliyor. Sınırlamalar G81/G82 ile güncellendi. Eski ve aşırı iddialar düzeltildi (bkz. §4). |

## 3. Araştırma entegrasyonu (G00–G82)

**Araştırma haritası** sekmesi 224 gerçek deneyi 13 yöntem ailesinde özetler (`services.FAMILY_GROUPS`). Her
ailenin en iyi Macro-F1 değeri, **ölçüldüğü kümeyle birlikte** verilir: validation (ham), validation (dev ofsetli)
ya da validation + dev çapraz uydurma. Farklı kümelerdeki değerlerin doğrudan karşılaştırılmaması gerektiği metinde
belirtilir.

Aileler ve gerçek deney sayıları: klasik ML 86, topluluk/füzyon/yığınlama 24, transformer ince ayarı 18, Türkçe ön
işleme 15, kodlayıcı/transfer 13, ordinal/çok görevli 12, veri merkezli 11, kayıp fonksiyonları 11, sınıf dengeleme
10, donmuş temsil 9, bilgi damıtma 8, karşıtlıklı öğrenme 4, cümle düzeyi 3.

Envanter filtrelenebilir. Filtreler: aile, aşama, "yalnız gerçek deneyler" ve yöntemde metin araması. Açılır
bölümlerde kayıtlı akademik grafikler (`reports/figures/final_g78/`) bulunur: yöntem kazançları, ablasyon,
maliyet-başarım, güven aralıkları ve Macro-F1 gelişimi.

**Neden T02 korunuyor** (Nihai seçim sekmesi):

1. M9 validation'da +0,0067 daha yüksek, ancak fark anlamlı değil (GA sıfırı kapsıyor, p_holm 0,85).
2. G33'te önceden kaydedilen terfi ölçütleri sağlanmadı.
3. M9'un göreli maliyeti 16,6×, boyutu 4,53 GB; T02'nin boyutu 0,44 GB.
4. Validation birçok kez kullanıldığı için seçim iyimserliği riski var.
5. G82 pilotlarının hiçbiri T02'yi anlamlı olarak geçemedi.

**Ayrım kuralları:** Validation ve test değerleri ayrı sekmelerde ve ayrı etiketlerle gösterilir. Test değerleri
yalnız "Bağımsız test" sekmesinde ve Genel Bakış'ta yer alır. Ham, dev ofsetli ve kalibre edilmiş sonuçlar ayrı ayrı
tanımlanır.

## 4. İnsan doğrulaması sekmesi (G81)

- A60, "yapay zekâ danışmanlı, tek değerlendiricili" bir doğrulama olarak sunulur. Bağımsız ya da kör insan
  etiketlemesi olarak sunulmaz.
- T02 satırı "bu kayıtlarla EĞİTİLDİ (örneklem-içi, iyimser)" etiketini taşır.
- Gösterilen değerler: %73,3 uyum (Wilson GA ile), κ 0,577 ve 3★ uyumu %25. 60 kayıttan genelleme yapılmaz.
  Yıldız etiketine göre ölçülen Nötr F1'in bir üst sınır olmadığı belirtilir.
- #10 ve #13 uyarıları etiket değiştirilmeden raporlanır.
- Yorum metni ve kişisel veri gösterilmez.

**Düzeltilen eski ve aşırı iddialar:**

- Sistem sayfasında "insan tarafından doğrulanmamıştır" yazıyordu. G81'den sonra bu ifade yanlıştı; düzeltildi.
- Veri lisansı kesin bilgi gibi sunuluyordu ("MIT lisansı"). Yerine "Kaggle sayfasında MIT olarak belirtilmiştir; G40'tan
  sonra yeniden doğrulanmadı" ifadesi kondu.
- Plato yorumu "kanıtlanmış matematiksel üst sınır değildir" ifadesiyle sınırlandı.

## 5. Gerçek tahminlerle davranış denetimi (T02, CPU)

| Girdi türü | Sonuç | Değerlendirme |
|---|---|---|
| İroni ("harika… bozuldu… tebrikler") | Olumlu %94, güven "Orta" | **Yanlış.** Açıklama "harika" ve "tebrikler" sözcüklerini öne çıkarıyor. Hata gizlenmedi ve demoda sınırlama olarak gösteriliyor. |
| Ortalama değerlendirme ("ne karşıladı ne hayal kırıklığı") | Olumsuz %67, güven "Düşük" | **Yanlış** (beklenen Nötr). Düşük güven uyarısı doğru şekilde gösteriliyor. |
| Karışık (ürün iyi, kargo kötü) | Nötr %76, güven "Düşük" | Makul |
| Çekinceli (beden sorunu) | Nötr %66 | Makul |
| Anlamsız harf dizisi | Reddedildi: "sözcüklerin hiçbiri eğitim verisinde görülmedi" | ✔ |
| Yalnız rakam | Reddedildi (harf yok) | ✔ |
| Yalnız emoji / İngilizce | Olumlu, güven "Düşük", girdi uyarısı | ✔ |
| 5 yıldız tahmini | "Deneysel" etiketiyle ayrı panelde | ✔ |

## 6. Doğrulama sonuçları (G83 sonunda ölçüldü)

| Denetim | Sonuç | Kanıt |
|---|---|---|
| Otomatik testler | **436 / 436 geçti**, 0 atlanan | `reports/final_evidence/uygulama/g83_kabul_kaydi.json` |
| Korunan artefakt bütünlüğü | 14 / 14 | `scripts/g70_butunluk.py` |
| Korunan dosya özetleri | 16 / 16 eşleşiyor | `services.verify_protected_hashes` |
| Gerçek tarayıcı kabulü | 30 / 30 adım; masaüstü 1440×900, tablet 820×1180, mobil 390×844 | `reports/final_evidence/uygulama/g83_tarayici_kabul.json` |
| Çevrimdışı benzetim | Dış adresler engellendi ve gerçek tahmin alındı | `masaustu/112_cevrimdisi_yorum_analizi.png` |
| Yatay taşma | Hiçbir sayfada ve görünümde yok (≤ 2 px) | aynı JSON |
| Ekran görüntüleri | 30 PNG, her biri < 1,4 MB | `reports/figures/uygulama_final/` |

Yeni regresyon testleri (`tests/test_g83.py`) şunları denetler:

- envanter ve aile özeti sayımları, her ailenin ölçüldüğü küme;
- eksik kanıt dosyasında güvenli dönüş;
- eksik dosyada özet denetiminin "eksik" raporlaması;
- yeni klonda eksik model mesajı;
- görünüm kaynaklarında eski veya aşırı iddia bulunmaması (sabit "213", "insan tarafından doğrulanmamıştır", kesin MIT);
- zor demo örnekleri;
- Model Laboratuvarı'nın yeni sekmeleri ve G81 ifadeleri;
- Genel Bakış'taki test metriklerinin dosyayla eşleşmesi;
- Sistem sayfasındaki özet düğmesi.

**Eksik artefakt davranışı:** Yeni bir klonda model dosyaları bulunmaz. Bu durumda uygulama hafif modele geçer; o da
yoksa README'deki "Model ve veri dosyaları (Git dışında)" tablosuna yönlendiren açık bir mesaj verir. Rapor ve
araştırma sayfaları modelsiz de çalışır. Kanıt JSON'u eksikse ilgili sekmede uyarı gösterilir ve istisna oluşmaz.

## 7. Bilinen açıklar

- Kenar çubuğu gezinme simgeleri, korunan `main.py` içinde Google Fonts SVG adresiyle tanımlıdır. Çevrimdışında
  simgeler boş görünür; metin ve işlev etkilenmez. Bu, tek dış ağ isteğidir.
- Konsoldaki 36 hata Streamlit'in derin bağlantılardaki `/_stcore/health` ve `host-config` 404 yoklamalarından ve
  çevrimdışı benzetimde engellenen yüklemelerden gelir. Uygulama hatası değildir.
- Veri kümesi lisansı G40'tan sonra yeniden doğrulanmadı. Proje kodu için bir lisans seçilmedi.
- A60 tek değerlendiricili ve yapay zekâ danışmanlıdır. İkinci değerlendirici (K1) isteğe bağlı olarak kaldı.
- Akademik rapor (Word/PDF) ve sunum bu aşamada hazırlanmadı (talimat gereği).
