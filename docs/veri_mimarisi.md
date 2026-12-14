# G05 — Bronze/Silver/Gold Veri Mimarisi

## Katmanlar ve kayıt hesabı

G05, G02’de doğrulanmış `data/raw/trendyol.csv` ve G04’te üretilen `data/processed/reviews_cleaned.csv` dosyalarını yeniden temizlemeden SQLite’a aktarır. Kaynak izi `source_row_id` ile korunur.

| Katman | SQLite nesnesi | Kayıt | İçerik |
|---|---|---:|---|
| Bronze | `bronze_reviews` tablosu | 110.180 | Kaynak sıra numarası, özgün ürün adı, özgün yorum, 1–5 puan; tekrarlar dahil ham kayıtlar |
| Silver | `silver_reviews` tablosu | 106.304 | G04 review ID, source row ID, özgün ve temiz metin, puan/sınıf, ham/temiz uzunluk, grup ve kalite bayrakları |
| Gold | `gold_model_ready` görünümü | 106.304 | Onaylı Gold alanları ve grup/çelişki metaverisi; `split` bu aşamada NULL |

Bronze eksi Silver 3.876 satırdır; bu sayı G04’te kaldırılan tam satır tekrarlarıyla eşleşir. Başka kayıt kaybı yoktur. Bronze–Silver bağı `source_row_id` yabancı anahtarıyla kurulur; Silver `review_id` ve kaynak satırı alanları benzersizdir.

## Gold ve model arayüzü

`gold_model_ready` G00 gereksinimlerindeki `review_id`, `product_name`, `review_body`, `clean_text`, `review_rating`, `sentiment_label`, `char_len`, `split` alanlarını taşır. Ayrıca `source_row_id`, `text_group_id`, puan/duygu çelişki ve boş metin bayrakları bulunur. `split` tüm Gold satırlarında NULL’dır; G06 ataması henüz yapılmamıştır.

`gold_text_model_input` dar arayüzü `clean_text` girdisini, `sentiment_label` hedefini ve izleme için `review_id`, `split`, `text_group_id` alanlarını sunar. Birincil metin modelinin girdisi yalnız `clean_text` olmalıdır. `review_rating`, ürün, kaynak kimliği, grup ve kalite bayrakları özellik değil; hedef oluşturma, izlenebilirlik veya analiz metaverisidir.

Etiketler yıldız puanından türetilen vekil sınıflardır: 1–2 Olumsuz, 3 Nötr, 4–5 Olumlu. Çelişkili puan/duygu grupları korunur ve bayraklanır; yeniden etiketleme veya çoğunluk oyu uygulanmaz.

## SQL analizleri

`sql/schema.sql` tabloları, kısıtları, indeksleri ve görünümleri kurar. `sql/analysis_queries.sql` yıldız/duygu dağılımı, ürün bazında yorum ve puan istatistikleri, sınıfa göre metin uzunluğu, temiz metin tekrar/çelişkileri, Bronze/Silver hesabı ve NULL split sayısını sorgular. Analizler Gold görünümü üzerinden çalışabilir; ürün adları yalnız veritabanı sorgusunda bulunur.

## Yeniden üretim ve bütünlük

Depo kökünden mevcut ortamla çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.etl
```

Veritabanı `data/database/reviews.db`, güvenli toplu ölçüm raporu `reports/metrics/etl_summary.json` konumuna yazılır. Pipeline geçici veritabanını aynı D: dizininde oluşturur, kayıtları tek transaction ile bulk insert eder; şema, sayım, yabancı anahtar ve `integrity_check` doğrulamaları geçmeden hedef veritabanını değiştirmez. G05 tarafından oluşturulmuş veritabanı tanınırsa tekrar çalıştırma onu ekleme yapmadan atomik olarak yeniler; tanınmayan mevcut dosyanın üzerine yazılmaz.

SQLite, işlenmiş CSV ve günlük/WAL/SHM yan dosyaları `.gitignore` ile Git dışında tutulur. Bu görevde model eğitimi, TF-IDF, veri bölme veya SQLite dışına ham veri aktarımı yapılmamıştır.
