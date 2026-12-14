# G04 — Türkçe Metin Ön İşleme ve Tekrar Güvenceleri

## Yöntem

Tek uygulama noktası `sentimenttr.preprocessing.preprocess_text`’tir; aynı kod tek metin çıkarımında ve vektörlü toplu işlemede kullanılır. İşlem sırası:

1. Unicode NFC.
2. Türkçe büyük harf eşlemesi `I → ı`, `İ → i`, ardından küçük harfe dönüştürme.
3. ASCII denetim karakterlerini boşluğa çevirme ve art arda boşlukları birleştirme.
4. E-posta, URL ve tanınabilir Türkiye cep telefonu biçimlerini sırasıyla `<email>`, `<url>`, `<phone>` ile maskeleme.
5. Boşlukları yeniden düzenleme.

Olumsuzluk, ekler, tekrar edilen harfler, noktalama, emoji ve anlamlı sayılar korunur. Durak sözcüğü çıkarma, kök bulma, lemmatizasyon, yazım düzeltme, çeviri veya metin kısaltma yapılmaz. Maskeleme sezgiseldir; anonimleştirme garantisi değildir.

Yıldız etiketleri G02 eşlemesiyle üretilir: 1–2 Olumsuz, 3 Nötr, 4–5 Olumlu. Çelişki durumunda etiket değiştirilmez ve çoğunluk oyu uygulanmaz.

## Tekrar politikası ve izlenebilirlik

Yalnız `product_name`, `review_rating`, `review_body` sütunlarının tümü aynı olan satırlarda ilk kaynak sırası korunur, sonraki tam tekrarlar kaldırılır. Farklı ürün, puan veya metni olan satırlar otomatik silinmez.

Her tutulmuş kayıt `source_row_id` (başlık hariç 1 tabanlı CSV satır sırası) ve buna bağlı deterministik `review_id` taşır. `text_group_id`, son `clean_text` değerinin SHA-256’sından türetilir; aynı temiz metin ürün/puan fark etmeksizin aynı gruba girer. Grup puanı ve duygu çelişkisi ayrı bayraklarla işaretlenir. Bu gruplar G06’da tek bölümde tutulmalıdır.

## Gerçek veri özeti

| Ölçüt | Sonuç |
|---|---:|
| Ham satır | 110.180 |
| Kaldırılan tam tekrar | 3.876 (Olumlu 3.703, Nötr 95, Olumsuz 78) |
| Diğer kaldırılan kayıt | 0 |
| Tutulan kayıt | 106.304 |
| Sınıf sayısı (ham → son) | Olumlu 98.946 → 95.243; Nötr 5.252 → 5.157; Olumsuz 5.982 → 5.904 |
| Sınıf payı (ham → son) | Olumlu %89,804 → %89,5949; Nötr %4,7667 → %4,8512; Olumsuz %5,4293 → %5,5539 |
| Sınıf içi tutma oranı | Olumlu %96,2576; Nötr %98,1912; Olumsuz %98,6961 |
| Ön işleme ile metni değişen kayıt | 60.484 |
| Boş temiz metin | 0 |
| Sezgisel maske eşleşmesi | E-posta 0, URL 0, telefon 0 |

Satır hesabı: 110.180 = 106.304 + 3.876 + 0. Ham dosyanın SHA-256’sı `ff7bc62104b7351484a97e139df5d362b5a5284bdb31a46436056b19087f6b18` olarak kaldı.

## Son temiz metin grupları

| Ölçüt | Sonuç |
|---|---:|
| Benzersiz `clean_text` / grup | 95.365 |
| Tekrarlı temiz metin grubu | 2.726 grup; 13.665 kayıt; ilk kayıt dışı tekrar 10.939 |
| Birden fazla puanlı grup | 987 grup; 8.616 kayıt |
| Birden fazla duygu sınıflı grup | 310 grup; 4.524 kayıt |
| Duygu çelişkisi kayıtları | Nötr 464, Olumlu 3.950, Olumsuz 110 |
| Normalizasyon kaynaklı yeni çakışma | 1.631 grup; 11.119 kayıt |
| Maskeleme kaynaklı yeni çakışma | 0 |

Farklı puanların aynı duygu sınıfında kalması yalnız `has_rating_conflict` bayrağını açar; `has_sentiment_conflict` yalnızca türetilen sınıflar farklıysa açılır. Çelişkili kayıtlar korundu, yeniden etiketlenmedi ve çıkarılmadı. G06’da grup bölünmesini önle; birincil değerlendirme gerçek etiket belirsizliğini temsil etmeye devam etsin.

## Model-ready ara dosya

`data/processed/reviews_cleaned.csv` alanları: `review_id`, `source_row_id`, `product_name`, özgün `review_body`, `clean_text`, `review_rating`, `sentiment_label`, `raw_char_len`, `char_len`, `text_group_id`, puan/duygu çelişki bayrakları ve boş temiz metin bayrağı. `char_len`, maskeleme dâhil son `clean_text` karakter uzunluğudur. Maske sayıları yalnızca güvenli toplu raporda tutulur.

İşlenmiş CSV ve özgün yorumlar yerel kalır ve Git tarafından yok sayılır. Güvenli agregatlar `reports/metrics/preprocessing_summary.json` dosyasındadır; rapor yorum veya ürün satırı içermez.

## Yeniden üretim ve sınırlamalar

Depo kökünden mevcut ortamla çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.preprocessing
```

İşleme deterministik/idempotenttir; G02 checksum’ı değişmeden doğrulanır. E-posta, URL ve telefon kuralları yaygın biçimleri hedefler; resmî kimlik numarası veya tüm kişisel bilgi türleri için tam tarama iddiası yoktur. Bu görevde split, ETL, SQLite, TF-IDF veya model eğitimi yapılmadı.
