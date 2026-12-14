# Veri Sözlüğü, SQLite Şeması ve Veri Kökeni

Bu belge yalnızca şema bilgisi ve toplu sayılar içerir; ham yorum metni yoktur.

- Tek doğruluk kaynakları:
  - şema: `sql/schema.sql`;
  - analiz sorguları: `sql/analysis_queries.sql`;
  - sayılar: `reports/metrics/etl_summary.json` ve `reports/metrics/split_summary.json`.
- SQLite şema sürümü: `PRAGMA user_version = 2`.

## 1. Köken (provenance)

| Adım | Girdi | Çıktı | Bütünlük kanıtı |
|---|---|---|---|
| G02 edinme | Kaggle *Trendyol Product Reviews and Ratings* (yayıncı `alpsencerzdemir`, MIT) | `data/raw/trendyol.csv` | SHA-256 `ff7bc621…6b18` (`dataset_verification.json`) |
| G04 ön işleme | ham CSV | `data/processed/reviews_cleaned.csv` | SHA-256 `200d96bc…5a19e` (`etl_summary.json`) |
| G05 ETL | işlenmiş CSV | `data/database/reviews.db` | `integrity_check = ok`, yabancı anahtar hatası 0 |
| G06 bölme | Silver | `silver_reviews.split` | Atama parmak izi `4aa0b26a…7aaa` (`split_summary.json`) |
| G09.2 dışa aktarım | train + validation | `data/export/sentimenttr_colab_v1.zip` | CSV SHA-256 `275733f3…8161`; test kaydı 0 |

Ham, işlenmiş, veritabanı ve dışa aktarım dosyaları `.gitignore` ile Git dışında tutulur.

## 2. Tablolar ve alanlar

### `bronze_reviews` (110.180 kayıt): Ham kaynak, tekrarlar dahil

| Alan | Tip | Kısıt | Açıklama |
|---|---|---|---|
| `source_row_id` | INTEGER | PK, > 0 | Başlık hariç, 1 tabanlı CSV satır sırası |
| `product_name` | TEXT | NOT NULL | Özgün ürün adı |
| `review_body` | TEXT | NOT NULL | Özgün yorum |
| `review_rating` | INTEGER | 1–5 | Müşterinin verdiği yıldız |

### `silver_reviews` (106.304 kayıt): Temizlenmiş, tekilleştirilmiş, etiketli

| Alan | Tip | Kısıt / aralık | Açıklama | Model girdisi mi? |
|---|---|---|---|---|
| `review_id` | TEXT | PK | `source_row_id` değerinden türetilen deterministik kimlik | Hayır (izleme) |
| `source_row_id` | INTEGER | UNIQUE, FK → bronze | Kaynak izi | Hayır |
| `product_name` | TEXT | NOT NULL | Ürün adı | Hayır (yalnızca analitik) |
| `review_body` | TEXT | NOT NULL | Özgün metin | Hayır |
| `clean_text` | TEXT | NOT NULL | G04 ön işlemesi: Unicode NFC, Türkçeye duyarlı küçük harf, e-posta/URL/telefon maskesi; olumsuzluk, emoji ve noktalama korunur | **Evet (tek girdi)** |
| `review_rating` | INTEGER | 1–5 | Gerçek yıldız | Hayır; yalnızca hedef türetme ve G22 yardımcı hedefi |
| `sentiment_label` | TEXT | Olumsuz / Nötr / Olumlu | 1–2 → Olumsuz, 3 → Nötr, 4–5 → Olumlu (vekil etiket) | Hedef |
| `raw_char_len` | INTEGER | ≥ 0 | Özgün metin karakter sayısı | Hayır |
| `char_len` | INTEGER | ≥ 0 | `clean_text` karakter sayısı (maskeler dahil) | Hayır |
| `text_group_id` | TEXT | NOT NULL | `clean_text` SHA-256 değeri; aynı temiz metin aynı grupta | Hayır; yalnızca sızıntı önleme ve bootstrap birimi |
| `has_rating_conflict` | INTEGER | 0/1 | Aynı metin farklı yıldızlarla geçiyor | Hayır |
| `has_sentiment_conflict` | INTEGER | 0/1 | Aynı metin farklı duygu sınıflarıyla geçiyor | Hayır |
| `is_empty_after_preprocessing` | INTEGER | 0/1 | Ön işleme sonrası boş metin (gözlenen: 0) | Hayır |
| `split` | TEXT | train / validation / test | G06 grup-farkındalıklı bölme | Hayır |

### Görünümler

| Görünüm | Amaç |
|---|---|
| `gold_model_ready` | G00 R3 Gold alanları ve grup/çelişki meta verisi |
| `gold_text_model_input` | Dar model arayüzü: `review_id`, `clean_text`, `sentiment_label`, `split`, `text_group_id` |
| `analysis_*` | SQL analizleri (bölüm 3) |

Kurallar:

- Silver'daki alanların hiçbiri NULL olamaz; tek istisna, G06'dan önceki `split` alanıdır.
- Gold katmanı Silver'ın görünümüdür; kayıt kaybı yoktur.

## 3. SQL analizleri (S1–S3) ve gerçek çıktılar

Özgün vize önerisi depoda bulunmadığından S1–S3 numaralandırması **varsayıma dayanır**: G00 R1 "S2 çıktısı" ifadesiyle duygu dağılımına atıf yapar. Bu belgede kullanılan eşleme aşağıdadır.

| Sorgu | `sql/analysis_queries.sql` görünümü | Gerçek çıktı |
|---|---|---|
| S1: Yıldız dağılımı | `analysis_star_rating_distribution` | 1★ 3.917 (%3,68) · 2★ 1.987 (%1,87) · 3★ 5.157 (%4,85) · 4★ 12.325 (%11,59) · 5★ 82.918 (%78,00) |
| S2: Duygu dağılımı | `analysis_sentiment_distribution` | Olumsuz 5.904 (%5,55) · Nötr 5.157 (%4,85) · Olumlu 95.243 (%89,59) |
| S3: Ürün bazında istatistik | `analysis_product_statistics` | 735 ürün; ürün başına yorum: en az 1, ortalama 144,6, en çok 1.301 |
| Ek: Uzunluk | `analysis_average_review_length` | Ortalama temiz karakter: Olumsuz 85,5 · Nötr 69,9 · Olumlu 67,7 |
| Ek: Tekrar ve çelişki | `analysis_duplicate_conflicts` | 95.365 benzersiz temiz metin; puan çelişkili 987 grup / 8.616 kayıt; duygu çelişkili 310 grup / 4.524 kayıt (Olumsuz 110, Nötr 464, Olumlu 3.950) |
| Ek: Katman hesabı | `analysis_bronze_silver_accounting` | 110.180 − 3.876 tam tekrar = 106.304; başka kayıp yok |

Toplamlar Gold kayıt sayısına eşittir: 5.904 + 5.157 + 95.243 = 106.304.

## 4. Bölme istatistikleri

| Bölüm | Kayıt | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|---:|
| train | 74.409 | 4.131 | 3.610 | 66.668 |
| validation | 15.949 | 887 | 774 | 14.288 |
| test | 15.946 | 886 | 773 | 14.287 |

- **Yöntem:** StratifiedGroupKFold (20 kat; 14/3/3 kat birleştirme), tohum 42, grup `text_group_id`.
- **Sızıntı denetimi:** Bölümler arasında grup, metin, `review_id` ve kaynak satırı örtüşmesi yok (0).
- **Train içi dev ayrımı (transformer):** fit 66.968, dev 7.441; grup-ayrık.

**Belgelenmiş sapma (G00 R7):** G00, "farklı sınıflı tekrar metinler modellemeden çıkarılır" diyordu. G04'te ise bu kayıtların korunmasına, bayraklanmasına ve gruplarının tek bölümde tutulmasına karar verildi (`docs/on_isleme.md`). Gerekçe: değerlendirme, gerçek etiket belirsizliğini temsil etmeye devam etmeli.
