# G03 — Keşifsel Veri Analizi ve Veri Kalitesi

## Kapsam

Analiz, G02’de doğrulanmış `data/raw/trendyol.csv` üzerinde betimleyici olarak yürütüldü. CSV SHA-256 değeri G02 raporundaki değerle eşleşti; ham dosya değiştirilmedi. Sınıflar insan anotasyonu değil, yıldız puanından türetilen vekil etiketlerdir: 1–2 Olumsuz, 3 Nötr, 4–5 Olumlu.

Tam veri kümesinde sınıfa koşullu sözcük özellikleri incelenmedi; TF-IDF, veri bölme, metin temizleme veya model eğitimi yapılmadı. Sezgisel dil/kişisel bilgi işaretleri yaklaşık taramalardır; tam tespit garantisi vermez.

## Veri ve sınıflar

110.180 satır ve 3 sütun (`product_name`, `review_rating`, `review_body`) bulunur. CSV saklama tipi metindir; puan sütunundaki 110.180 değer de 1–5 aralığında tamsayı metni olarak doğrulanmıştır. Eksik, boş, yalnızca boşluk içeren, geçersiz puanlı veya hatalı sütun sayılı kayıt yoktur.

| Puan | Yorum | Pay |
|---:|---:|---:|
| 1 | 3.974 | %3,61 |
| 2 | 2.008 | %1,82 |
| 3 | 5.252 | %4,77 |
| 4 | 12.646 | %11,48 |
| 5 | 86.300 | %78,33 |

| Sınıf | Yorum | Pay |
|---|---:|---:|
| Olumsuz | 5.982 | %5,43 |
| Nötr | 5.252 | %4,77 |
| Olumlu | 98.946 | %89,80 |

Olumlu/Olumsuz oranı 16,54:1; Olumlu/Nötr oranı 18,84:1; iki azınlık sınıfının kendi oranı 1,14:1’dir. Her kaydı Olumlu tahmin eden teorik ham-dağılım tabanı doğruluğu %89,80, Macro-F1’i 0,3154’tür. Bunlar eğitilmiş model sonucu değildir. Doğruluk tek başına yetersizdir; azınlık sınıflarının başarısız olduğu bir model de yüksek doğruluk gösterebilir.

## Yorum uzunluğu ve ürün yoğunluğu

| Ölçü | Karakter | Boşluk tabanlı sözcük |
|---|---:|---:|
| En az / en çok | 1 / 358 | 1 / 70 |
| Ortalama / medyan | 68,58 / 48 | 10,19 / 7 |
| p90 / p95 / p99 | 147 / 196 / 337 | 22 / 29 / 47 |
| Eşik altındaki çok kısa yorum | ≤5 karakter: 258 | ≤3 sözcük: 21.404 |

Karakter uzunluğu p99’unu aşan 1.095 yorum vardır. Tanısal NFC/Türkçe I/İ/boşluk normalizasyonundan sonra boşalan kayıt yoktur. Sınıf medyan karakter uzunlukları Olumsuz 64, Nötr 49, Olumlu 47; medyan sözcük sayıları sırasıyla 10, 8, 7’dir. Bu farklar betimleyicidir; sınıf koşullu özellik seçimi için kullanılmadı.

735 ürün için ürün başına yorum medyanı 90, ortalaması 149,90, p90’ı 343 ve en yükseği 1.338’dir. En yoğun ilk %1 ürün yorumların %7,36’sını, ilk %5 %23,62’sini, ilk %10 %37,63’ünü taşır; 334 ürünün her birinde 100’den fazla yorum vardır ve bu ürünler toplam yorumların 91.884’ünü içerir. Ürün kimliği G06’da grup/sızıntı dayanıklılığı kararı için önemlidir.

## Dilsel ve biçimsel göstergeler

| Sezgisel gösterge | Yorum sayısı | Pay |
|---|---:|---:|
| Türkçeye özgü karakter | 101.988 | %92,56 |
| Büyük harf içeren | 62.734 | %56,94 |
| Küçük harf içeren | 109.623 | %99,49 |
| Noktalama işareti içeren | 33.175 | %30,11 |
| Emoji aralıklarında karakter içeren | 9.056 | %8,22 |
| Rakam içeren | 11.823 | %10,73 |
| Tekrarlı karakter dizisi | 3.829 | %3,48 |
| URL/e-posta/Türkçe telefon sezgisi | 0 / 0 / 0 | sezgisel eşleşme yok |

Önceden tanımlı olumsuzluk taramasında “değil” 3.024, “yok” 2.443, “hiç” 2.054, “asla” 1.044, “olmadı” 706, “beğenmedim” kalıpları 477 ve “olmamış” 40 yorumda eşleşti. Bu eşleşmeler birbiriyle örtüşebilir. Basit olumlu ve olumsuz ipucu listelerinin ikisi birden 3.647 yorumda bulundu. Sınıf koşulu kullanılmadan “ve”, “bir”, “bu”, “çok”, “daha”, “ürün”, “ama”, “fakat”, “için”, “ile”, “var” sözcüklerinin toplam geçişleri makinece okunabilir rapordadır; bu liste özellik seçimi veya duygu sözlüğü değildir.

## Tekrar ve çelişki tanımları

A: tüm özgün CSV sütunlarında tam satır; B: birebir ham metin, ürünler arası; C: birebir ham metin, aynı ürün içinde; D: tanısal normalize metin, ürünler arası; E: tanısal normalize metin, aynı ürün içinde. D/E normalizasyonu yalnızca teşhis içindir: Unicode NFC, Türkçe I→ı ve İ→i eşlemesi, küçük harf ve ardışık boşlukları tek boşluğa indirme. Boş metinler B–E gruplarından çıkarıldı.

| Tanım | Tekrarlı grup | Etkilenen satır | İlk satır dışındaki tekrar | Farklı puanlı grup / satır | Çelişkili sınıf grubu / satır |
|---|---:|---:|---:|---:|---:|
| A — tüm özgün sütunlarda tam satır | 3.618 | 7.494 | 3.876 | 0 / 0 | 0 / 0 |
| B — ham metin, ürünler arası | 5.268 | 18.375 | 13.107 | 925 / 8.001 | 269 / 3.980 |
| C — ham metin, aynı ürün | 3.795 | 7.970 | 4.175 | 290 / 779 | 76 / 198 |
| D — normalize metin, ürünler arası | 5.321 | 20.136 | 14.815 | 987 / 9.688 | 310 / 5.245 |
| E — normalize metin, aynı ürün | 4.073 | 8.934 | 4.861 | 407 / 1.243 | 105 / 317 |

Puan farklılığı ile duygu çelişkisi aynı değildir: 4 ve 5 yıldız gibi puanlar farklı olsa da ikisi Olumlu sınıfındadır. Örneğin B’de 925 grup ve 8.001 satır farklı puan içerirken yalnızca 269 grup ve 3.980 satır birden fazla duygu sınıfı içerir. Normalize D tanımında 987 puan çakışmalı grup görülür; bu da tarihsel 978 değildir. Ölçüm tanımı değiştirilerek 978’e zorlanmadı.

### Alternatif tekilleştirme politikaları

| Politika | Silinen Olumsuz | Silinen Nötr | Silinen Olumlu | Toplam | Sınıf içi kayıp (Olumsuz / Nötr / Olumlu) |
|---|---:|---:|---:|---:|---|
| Yalnız tam satır fazlası | 78 | 95 | 3.703 | 3.876 | %1,30 / %1,81 / %3,74 |
| Normalize metinde tek temsilci; duygu çelişkili grupları karantinaya al | 261 | 575 | 14.289 | 15.125 | %4,36 / %10,95 / %14,44 |
| Tüm kayıtları koru, normalize metin grubunu tek bölmede tut | 0 | 0 | 0 | 0 | %0 / %0 / %0 |
| Duygu çelişkili normalize grupları model dışında karantinaya al | 113 | 479 | 4.653 | 5.245 | %1,89 / %9,12 / %4,70 |
| Çelişkili grupları yalnız eğitim bölümünde tut | 0 | 0 | 0 | 0 | %0 / %0 / %0 |

Kayıp sütunları her politikada aynı ham başlangıç sınıf sayılarına göre hesaplandı. İkinci politika, tutarlı gruplarda bir temsilci bırakır; sınıfı çelişen normalize grupların tüm satırlarını karantinaya alır. Dördüncü politika yalnız çelişkili grupları karantinaya alır. Bu senaryolar ham veriye uygulanmadı.

### G04/G06 için öneri

1. G04/G05’te yalnız tüm özgün sütunları aynı olan tam satırların fazlasını kaldır; işlem öncesi/sonrası sınıf sayılarını kaydet.
2. Aynı normalize metni taşıyan kayıtları ürünler arasında da tek grup olarak tanımla ve G06’da grubu bölümler arasında bölme. Aynı sınıftaki tekrar puanlarını sessizce çelişkili etiket sayma.
3. Duygu sınıfı çelişkili 5.245 normalize satırı silme. G04/G05’te işaretleyip ayrı tut; G06’da doğrulama/test sızıntısına izin verme. İnsan incelemesi G11’de yapılana kadar bunları ana doğrulama/test kohortundan dışlamak en temiz değerlendirme seçeneğidir; bu karar Nötr sınıfın %9,12’sini, Olumsuzun %1,89’unu etkilediğinden sınıf kaybı raporlanmalı ve azınlık örnekleri ayrıca silinmemelidir. Alternatif olarak grupları yalnız eğitimde tutma seçeneği, çelişkili etiket gürültüsünü eğitimde bırakır.
4. G06’dan önce her politikadaki sınıf kaybını yeniden hesapla; seçimi nihai test performansına göre yapma.

## Sonraki modelleme için çıkarımlar

Çoğunluk sınıfı tabanı %89,80 doğrulukla yanıltıcı derecede yüksek görünür; Macro-F1 0,3154 olduğundan doğruluk tek başına raporlanmamalıdır. Logistic Regression için sınıf ağırlığını doğrulama kümesinde değerlendirmek; Macro-F1’i birincil ölçüt, sınıf bazlı recall’ı özellikle Nötr/Olumsuz için izlemek uygundur. Multinomial Naive Bayes ağırlıklandırma seçenekleriyle karşılaştırılmalı; opsiyonel LinearSVC ancak doğrulama sonuçlarıyla değerlendirilmelidir. Seyrek TF-IDF üzerinde otomatik SMOTE veya keyfî undersampling önerilmez.

Türkçe I/İ eşlemesini ve NFC’yi koruyan küçük harf dönüşümü; ardışık boşluk normalizasyonu; noktalama/emoji/rakamları başlangıçta silmeyen bir taban çizgisi; sözcük ve `char_wb` TF-IDF karşılaştırması G04/G07 için makul adaylardır. Olumsuzluk sözcükleri (“değil”, “yok”, “hiç”) korunmalıdır. Tekrarlı harf ve yazım çeşitliliği, karakter n-gramlarının değerini sınamak için gerekçe sağlar; kararlar G06 sonrası eğitim kümesinde doğrulanmalıdır. Kök bulma veya agresif normalizasyon bu EDA’dan çıkarılamaz.

## Yeniden üretim ve çıktılar

Depo kökünden mevcut sanal ortamla:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.eda
```

Makinece okunabilir özet `reports/metrics/eda_summary.json`; toplu CSV tabloları `reports/metrics/eda_*.csv`; yedi Türkçe görsel `reports/figures/eda/`; çalıştırılabilir açıklamalı notebook `notebooks/01_veri_analizi.ipynb` konumundadır. Notebook yürütme çıktıları yalnızca proje içindeki `.tmp/` altında tutulur; izlenen notebook çıktısızdır. Çıktılarda ham yorum veya ürün adı yayımlanmaz.
