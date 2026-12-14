# Veri Kaynağı ve G02 Doğrulaması

## Kaynak ve köken bilgisi

- Veri kümesi: *Trendyol Product Reviews and Ratings Dataset*
- Yayıncı: `alpsencerzdemir`
- Resmî kaynak: [Kaggle veri kümesi sayfası](https://www.kaggle.com/datasets/alpsencerzdemir/trendyol-product-reviews-and-ratings-dataset)
- Kaggle sayfasında görülen lisans: MIT
- Sayfa sürümü: 1; sayfada gösterilen dosya: `trendyol.csv` (16,56 MB)
- Sayfa açıklamasına göre yorumlar ve puanlar Trendyol.com'dan web kazıyıcı ile toplanmıştır. Açıklamada [kazıyıcı kaynak kodu](https://github.com/Alpsencer68/trendyol_comment_scraper) bağlantısı da yer alır.
- Yerel arşivin resmî yayımla aynı dosya olduğu kanıtlanmamıştır. Kaggle sayfasında yerel arşivle karşılaştırılabilecek yetkili SHA-256 veya eşdeğer checksum sunulmadığından dosya eşitliği iddia edilmez.
- MIT bilgisi herkese açık Kaggle sayfasından doğrulanmış, 14.12.2026'da Kaggle genel API'sinden yeniden teyit edilmiştir (`licenseName: MIT`, toplam 16.559.393 bayt; kayıt: `reports/final_evidence/veri/kaggle_lisans_dogrulamasi.json`). Lisans etiketi yükleyenin beyanıdır; kazınmış içerik üzerindeki platform koşulları ayrıca değerlendirilmemiştir. Önceki proje önerisindeki lisans ifadesi tarihsel beyan olup bu doğrulamanın kaynağı değildir.

## Edinim ve dosya bütünlüğü

Mevcut yerel `trendyol.csv.zip` arşivi yeniden indirilmeden salt okunur kaynak olarak kullanıldı. ZIP üyeleri listelendi, yol güvenliği ve CRC denetlendi; yalnızca `trendyol.csv` proje içindeki `data/raw/` dizinine çıkarıldı. Arşiv ve CSV Git dışında tutulur.

| Dosya | Boyut (bayt) | SHA-256 |
|---|---:|---|
| Kaynak arşiv ve proje kopyası (`trendyol.csv.zip`) | 3.166.972 | `8f241151d2a12a867639676da6a690005c9db6b1a18d4e8cf67b6ecf00c70725` |
| ZIP içindeki CSV (`trendyol.csv`) | 16.559.393 | `ff7bc62104b7351484a97e139df5d362b5a5284bdb31a46436056b19087f6b18` |

Kaynak ve kopya arşiv checksum’ları eşleşti; edinim öncesi ve sonrası kaynak checksum’ı aynı kaldı. Çıkarılan CSV’nin checksum’ı ZIP üyesinden akış halinde hesaplanan değerle eşleşti. Arşivde tek dosya vardı: `trendyol.csv` (sıkıştırılmış üye boyutu 3.166.810 bayt). Yürütülebilir dosya, güvensiz yol veya CRC hatası bulunmadı.

## CSV şeması ve temel doğrulama

- Kodlama: UTF-8; BOM yok.
- Ayraç: virgül.
- Başlık: `product_name`, `review_rating`, `review_body`.
- CSV ayrıştırıcısının alan türü metindir; `review_rating` değerlerinin tamamı 1–5 aralığında geçerli tamsayı metni olarak doğrulandı.
- Satır sayısı: 110.180; boş olmayan benzersiz ürün adı: 735.
- Zorunlu sütun eksiği veya beklenmeyen sütun: yok.
- Sütun sayısı başlıkla uyuşmayan bozuk kayıt: 0.
- Eksik hücre: 0; yalnızca boşluk içeren hücre: 0.
- Geçersiz, aralık dışı veya tamsayı olmayan puan: 0.
- CSV tam dosya olarak UTF-8 ile okundu; Türkçe karakterleri koruyan sentetik test de geçti.

| Puan | Satır |
|---:|---:|
| 1 | 3.974 |
| 2 | 2.008 |
| 3 | 5.252 |
| 4 | 12.646 |
| 5 | 86.300 |

Onaylı eşleme ile Olumsuz 5.982 (%5,43), Nötr 5.252 (%4,77), Olumlu 98.946 (%89,80) bulundu. Bunlar temel doğrulama toplamlarıdır; EDA, temizleme veya etiket düzeltmesi değildir.

## Yinelenen kayıt ve puan çakışmaları

Tanımlar ham `review_body` değerinin birebir eşitliğine dayanır; boş ve yalnızca boşluk içeren metinler metin gruplarından çıkarılır. Puan çakışması geçerli tamsayı yıldız puanlarının farklı olmasıdır. Duygu çakışması, 1–2 Olumsuz, 3 Nötr, 4–5 Olumlu eşlemesinden sonra sınıfların farklı olmasıdır.

| Ölçüm | Doğrulanan değer |
|---|---:|
| Tam yinelenen satırların ilkinden sonraki sayısı | 3.876 |
| Tam yinelenen gruplardaki toplam satır | 7.494 |
| Tam yinelenen grup sayısı | 3.618 |
| Boş olmayan benzersiz ham yorum metni | 97.073 |
| Birden fazla geçerli puana sahip benzersiz ham metin grubu | 925 |
| Bu puan çakışmalı gruplardaki satır | 8.001 |
| Bu gruplarda ilk satır dışındaki satır | 7.076 |
| Birden fazla duygu sınıfına sahip benzersiz ham metin grubu | 269 |
| Bu duygu çakışmalı gruplardaki satır | 3.980 |

Önceki proje önerisindeki 978 değeri, açık ve birebir ham metin tanımıyla yeniden üretilemedi: çakışmalı metin grubu sayısı 925, bu gruplardaki satır sayısı 8.001, ilk satır dışındaki tekrar sayısı 7.076’dır. Bu temel sayımların hiçbiri 978 değildir. Sayıyı yakalamak için tanım değiştirilmedi; normalleştirme ve ürün anahtarı varyantları bu görevde denenmedi. Ayrıntılı tekrar/çelişki politikası G03 ve G04’te ele alınacaktır.

| Ölçüt | Önceki öneride bildirilen | G02’de doğrulanan |
|---|---:|---:|
| Yorum satırı | 110.180 | 110.180 |
| Benzersiz ürün | 735 | 735 |
| Eksik değer | 0 | 0 |
| Olumlu / olumsuz / nötr | %89,8 / %5,4 / %4,8 | %89,80 / %5,43 / %4,77 |
| Tam yinelenen satırların ilkinden sonraki sayısı | 3.876 | 3.876 |
| Farklı puanlı yinelenen metin | 978 | 925 metin grubu; gruplarda 8.001 satır |

Öneri sütunu bağımsız veri kaynağı değildir; yalnızca tarihsel olarak bildirilen değerleri gösterir.

## Yeniden üretim ve gizlilik

Sanal ortamda `TRENDYOL_ARCHIVE` değişkenine yerel ZIP dosyasının yolu verildikten sonra depo kökünde çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.dataset --archive $env:TRENDYOL_ARCHIVE
```

Komut hedefteki farklı dosyaların üzerine yazmaz; aynı kaynakla yeniden çalıştırma idempotenttir. Makinece okunabilir, yalnızca kaynak metaverisi, checksum ve agregat içeren rapor `reports/metrics/dataset_verification.json` konumuna yazılır. Arşiv ve CSV `data/raw/` içinde kalır ve Git tarafından yok sayılır. Rapor yorum metni, ürün satırı, yerel kaynak yolu veya kimlik bilgisi içermez.

Lisans metaverisi MIT olsa da bu, kullanıcı yorumlarının kişisel bilgi içermediğini veya ham veri kopyalarının yeniden dağıtımının her koşulda uygun olduğunu tek başına kanıtlamaz. Ham arşiv ve CSV depoya eklenmez; kişisel bilgi maskeleme ve veri işleme G04/G05 kapsamındadır.
