# Veri Ayrımı ve Sızıntı Önleme (G06)

Bu belge, SentimentTR Gold kayıtlarının eğitim / doğrulama / test bölümlerine nasıl
ayrıldığını, hangi sızıntı denetimlerinin yapıldığını ve bilinen sınırlamaları açıklar.
Tüm sayılar `reports/metrics/split_summary.json` dosyasından alınmıştır.

## Yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.splitting
```

Doğru sıra: `sentimenttr.etl` (G05) → `sentimenttr.splitting` (G06).
G05 veritabanını sıfırdan kurduğu için `split` alanları yeniden NULL olur; bu durumda G06
tekrar çalıştırılmalıdır. Aynı tohumla aynı atamalar ve aynı fingerprint elde edilir.
G07 ve sonraki eğitim kodları `require_complete_splits()` korumasını çağırır; NULL veya
geçersiz `split` değeri olan bir veritabanıyla eğitim başlamaz.

## Yöntem

- **Gruplama anahtarı:** `text_group_id` (son `clean_text` metninin SHA-256 kimliği).
  Aynı metne sahip tüm kayıtlar — ürün ve etiketten bağımsız olarak — aynı bölüme düşer.
- **Algoritma:** `StratifiedGroupKFold` (20 kat, `shuffle=True`, tohum 42). Katlar 14/3/3
  olarak train/validation/test bölümlerine birleştirilir (%70/%15/%15).
- **Karışık etiketli gruplar** çoğunluk etiketine indirgenmez; tabakalama kayıt düzeyindeki
  gerçek sınıf sayılarıyla yapılır.
- **Aday seçimi:** Katların bölümlere 512 deterministik permütasyonu denenir; bölüm boyutu ve
  sınıf oranı sapmalarının kareleri toplamı (çelişkili grup dağılımı için küçük ağırlıkla)
  en düşük olan seçilir. Seçimde **hiçbir model performansı kullanılmaz.**
- Hiçbir kayıt silinmez, yeniden etiketlenmez; çelişkili kayıtlar bilinçli olarak eğitime
  yığılmaz.

## Sonuçlar

| Bölüm | Kayıt | Oran | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|---:|---:|
| Train | 74.409 | %69,996 | 4.131 (%5,552) | 3.610 (%4,852) | 66.668 (%89,597) |
| Validation | 15.949 | %15,003 | 887 (%5,562) | 774 (%4,853) | 14.288 (%89,586) |
| Test | 15.946 | %15,000 | 886 (%5,556) | 773 (%4,848) | 14.287 (%89,596) |
| **Toplam** | **106.304** | | 5.904 (%5,554) | 5.157 (%4,851) | 95.243 (%89,595) |

- En büyük bölüm boyutu sapması: 0,0036 yüzde puan (hedef < 0,5).
- En büyük sınıf oranı sapması: 0,0094 yüzde puan (hedef < 0,5).

### Çelişkili gruplar

| Bölüm | Duygu çelişkili grup | Etkilenen kayıt | Puan çelişkili grup | Etkilenen kayıt |
|---|---:|---:|---:|---:|
| Train | 215 | 3.179 | 685 | 5.976 |
| Validation | 47 | 686 | 149 | 1.302 |
| Test | 48 | 659 | 153 | 1.338 |
| **Toplam** | **310** | **4.524** | **987** | **8.616** |

Böylece doğrulama ve test bölümleri, yıldız puanından türetilen etiketlerin gerçekçi
belirsizliğini de içerir.

## Sızıntı ve bütünlük denetimleri

Bölümler arası kesişim (hepsi 0): `review_id`, `source_row_id`, `text_group_id`, `clean_text`.
Ek olarak doğrulananlar: eksik/geçersiz `split` yok; 106.304 kaydın tamamı tam bir kez atanmış;
her bölümde üç sınıf mevcut; etiketler ve çelişki bayrakları değişmemiş; SQLite
`integrity_check = ok`, `foreign_key_check` ihlali 0. Atamalar tek bir `BEGIN IMMEDIATE`
işlemiyle yazılır; herhangi bir denetim başarısız olursa işlem geri alınır.

## SQLite entegrasyonu

Gold görünümleri salt okunurdur; atama, `silver_reviews.split` sütununa (CHECK kısıtlı,
indeksli) yazılır ve `gold_model_ready` / `gold_text_model_input` görünümleri bu sütunu
sunar. Şema sürümü 2'dir; sürüm 1 veritabanları G06 tarafından yerinde taşınır.
Tohum, algoritma, veri kümesi ve atama fingerprint'leri `etl_metadata` tablosunda saklanır.

## Test bölümünün dondurulması

| Alan | Değer |
|---|---|
| Veri kümesi fingerprint | `9fc45bc30727cb7b43bf98ac73cf53d513392591d2e0095e68d1bf9da487b2d4` |
| Atama fingerprint | `4aa0b26ace49a6302b1837cd9b7bd46579a6a6fc4d61797593b238081a7f7aaa` |
| Tohum | 42 |

Fingerprint'ler `review_id` sırasına göre kanonikleştirilmiş sütunlardan hesaplanır; satır
sırasından bağımsızdır. Mevcut tamamlanmış bir bölme farklı bir atamayla **üzerine yazılmaz**.
Satır düzeyindeki manifest (`data/processed/split_manifest.csv`) yalnızca yereldir ve Git
dışındadır. Bu noktadan sonra test bölümü model geliştirmede kullanılmaz; yalnızca G10'daki
nihai değerlendirmede bir kez kullanılır.

## Sınırlamalar

- Yalnızca **birebir aynı** normalize metinler gruplanır. Anlamca yakın kopyalar (ör. tek
  karakter farkı, eş anlamlı ifadeler) farklı bölümlere düşebilir; maliyetli bulanık eşleme
  veya gömme benzerliği bu aşamada uygulanmadı.
- `StratifiedGroupKFold` ~95 bin grupta yavaş çalışır (tam çalıştırma ~70 sn).
- Etiketler yıldız puanından türetilen zayıf denetimdir; çelişkili gruplar bu belirsizliği
  yansıtır ve G11'de ayrıca incelenecektir.
