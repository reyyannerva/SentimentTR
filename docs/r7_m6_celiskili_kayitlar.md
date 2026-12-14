# R7 / M6 — Çelişkili Kayıt Sapma Analizi (G30)

**Kaynak ve kapsam:**

- Kanıt: [`reports/metrics/g30_celiskili_kayitlar.json`](../reports/metrics/g30_celiskili_kayitlar.json).
- Üreten komut: `python -m sentimenttr.conflict_analysis`.
- Hiçbir etiket, puan veya kayıt değiştirilmedi.
- Test bölümünde model değerlendirmesi yapılmadı. Test sütunlarındaki sayılar yalnızca G06'da zaten raporlanmış betimsel
  sayımlardır.

## 1. Planlanan ve uygulanan politika

| | G00 planı (R7) | Uygulanan (G04–G06) |
|---|---|---|
| Aynı normalize metin, farklı duygu sınıfı | Modellemeden **çıkarılır** | **Korunur**, Silver'da `has_sentiment_conflict = 1` ile işaretlenir |
| Aynı metin, farklı puan (aynı sınıf) | Belirtilmemiş | Korunur, `has_rating_conflict = 1` |
| Sızıntı önleme | Ayrımdan önce tekilleştirme | Aynı `text_group_id`'nin tümü tek bölüme gider (StratifiedGroupKFold) |
| Birebir tekrar (aynı ürün + metin + puan) | Çıkarılır | 3.876 satır çıkarıldı (Bronze 110.180 → Silver 106.304) |

**Sapma:** Planlanan çıkarma uygulanmadı. Yerine bayraklama ve grup-ayrık ayrım uygulandı. Gerekçe ve etkisi aşağıda
ölçülüyor. G00 §2'deki "978 farklı puanlı tekrar" değeri ham metinde yeniden üretilemedi. Normalize metinde 987 grup
bulundu ve aşağıdaki "puan çelişkili grup" sayısıyla birebir aynı.

## 2. Gerçek veri bulguları (Silver, 106.304 kayıt)

| Ölçüt | Değer |
|---|---:|
| Metin grubu | 95.365 |
| Birden çok kayıtlı grup | 2.726 grup / 13.665 kayıt |
| Birden çok bölüme yayılan grup | **0** (sızıntı yok) |
| Puan çelişkili grup / kayıt | 987 / 8.616 (%8,1) |
| ...bunlardan duygu sınıfı aynı kalan | 677 grup |
| Duygu çelişkili grup / kayıt | **310 / 4.524 (%4,3)** |
| Puan aralığı dağılımı (987 grup) | 1★: 708 · 2★: 223 · 3★: 30 · 4★: 26 |
| Grup medyanından ortalama mutlak sapma | 0,30★ (292 kayıt ≥ 2★ sapıyor) |
| Çelişkili kayıtların ortalama uzunluğu | 14,6 karakter (çelişkisizlerde 71,2) |
| En büyük çelişki grubu | 299 kayıt |
| İlk 10 grubun kayıt payı | %35,9 |
| Silver bayrakları ile yeniden hesap uyumu | Her iki bayrak için tam uyum |

### Çelişki türleri

| Tür | Grup | Kayıt |
|---|---:|---:|
| Nötr–Olumlu | 228 | 3.196 |
| Olumsuz–Nötr–Olumlu | 24 | 1.009 |
| Olumsuz–Olumlu | 39 | 270 |
| Olumsuz–Nötr | 19 | 49 |

### Sınıf bazlı çelişki oranı

Oran, ilgili sınıftaki kayıtların duygu çelişkili gruplarda bulunan payıdır.

| Bölüm | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Tümü | %1,9 | **%9,0** | %4,1 |
| Train | %1,7 | %8,0 | %4,2 |
| Validation | %2,5 | %10,7 | %4,1 |
| Test (betimsel) | %2,0 | %12,2 | %3,8 |

**Yorum:** Nötr kayıtlar çelişkili gruplarda orantısız biçimde fazla. En sık çelişki kalıpları kısa ve genel olumlu
ifadelerdir:

| Kalıp | Kayıt | Olumsuz / Nötr / Olumlu |
|---|---:|---|
| "güzel ürün" | 299 | 3 / 16 / 280 |
| "güzel beğendim" | 252 | 0 / 16 / 236 |
| "gayet güzel" | 200 | 0 / 4 / 196 |
| "çok beğendim" | 180 | 0 / 5 / 175 |
| "teşekkürler" | 162 | 0 / 2 / 160 |

Yani 3★ veren bazı kullanıcılar metne olumlu bir kalıp yazıyor. Metin ile yıldız tutarsız; bu bir **etiket gürültüsü
kaynağıdır**.

## 3. Yalnızca metne bakan modeller için hata tabanı

**Neden bir taban var?** Aynı metne farklı etiket verilmişse, metne bakan hiçbir model o grubun hepsini doğru bilemez. En
iyi strateji grup çoğunluğunu tahmin etmektir.

| Bölüm | Zorunlu hata | En yüksek doğruluk | En yüksek Nötr duyarlılığı | En yüksek Olumsuz duyarlılığı |
|---|---:|---:|---:|---:|
| Train | 326 (247'si Nötr) | 0,9956 | **0,932** | 0,990 |
| Validation | 101 (71'i Nötr) | 0,9937 | **0,908** | 0,982 |

**Sonuç:**

- Validation'da Nötr kayıtların en az %9,2'si yalnızca birebir aynı metin çelişkileri yüzünden yanlış olmak zorundadır.
- Bu bir *alt sınırdır*. Anlamca aynı ama farklı yazılmış kalıplar ("çok güzel" ile "çok güzell") gerçek tavanı daha da
  düşürür.

## 4. Modelin çelişkili kayıtlardaki davranışı (T02, validation)

| Alt küme | Kayıt | Doğruluk | Macro-F1 | Olumsuz F1 | Nötr F1 | Olumlu F1 |
|---|---:|---:|---:|---:|---:|---:|
| Çelişkili | 686 | 0,844 | 0,536 | 0,250 | 0,437 | 0,921 |
| Çelişkisiz | 15.263 | 0,925 | 0,694 | 0,728 | 0,385 | 0,969 |
| Tümü | 15.949 | 0,922 | 0,692 | 0,719 | 0,391 | 0,967 |

**Okuma:**

- Nötr duyarlılığı çelişkili gruplarda 0,458, dışında 0,434. Model kalıp ifadelerin bir kısmını Nötr'e çekiyor; bu
  aynı kalıbın Olumlu kayıtlarında yanlış Nötr üretiyor (Olumlu F1 0,921).
- Çelişkili kayıtların payı küçük (%4,3). Bu yüzden genel Macro-F1'e etkisi sınırlı.
- **Nötr zayıflığının asıl kaynağı çelişkisiz kayıtlardadır** (Nötr F1 0,385). Bu kayıtlar karışık, çekinceli ve yıldızla
  zayıf ilişkili metinlerdir; ayrıntı için bkz. [g32_kok_neden_analizi.md](g32_kok_neden_analizi.md).

## 5. G00 politikası uygulansaydı (karşı-olgusal; veri değiştirilmedi)

| Bölüm | Olumsuz kaybı | Nötr kaybı | Olumlu kaybı |
|---|---:|---:|---:|
| Train | 70 (%1,7) | **287 (%8,0)** | 2.822 (%4,2) |
| Validation | 22 (%2,5) | **83 (%10,7)** | 581 (%4,1) |
| Test | 18 (%2,0) | **94 (%12,2)** | 547 (%3,8) |

**Alternatif:** Grup çoğunluğunu tutup yalnızca azınlık etiketlerini çıkarmak 69 Olumsuz, **363 Nötr** ve 90 Olumlu kaydı
siler.

**Değerlendirme:**

- G00 politikası en zor sınıftan (Nötr) orantısız kayıt siler.
- Bunu değerlendirme bölümlerinde de yapar ve zor örnekleri kaldırarak metrikleri yapay olarak iyileştirirdi. Bu, proje
  kuralıyla ("azınlık örnekleri başarıyı artırmak için silinmez") çelişir.
- Uygulanan politika (koru + bayrakla + grup-ayrık böl) bu nedenle bilimsel olarak daha savunulabilirdir.
- Gürültü yönetimi değerlendirme verisine değil, yalnızca eğitim tarafına aittir. Etiket değiştirmeyen ağırlıklandırma
  deneyleri: Aile I, I01/I02.

## 6. Kalan sınırlılıklar

- Yalnızca birebir aynı normalize metin çelişkisi ölçüldü. Yakın tekrarlar G19'da ayrıca ele alındı.
- Çelişkinin nedeni metinden bilinemez: kullanıcı hatası, farklı ürün veya gerçek görüş farkı olabilir. Gerçek gürültü
  oranı K1 / R15 insan incelemesiyle tahmin edilmelidir.
- R7 durumu: **KISMİ → BELGELENMİŞ SAPMA (gerekçeli)**. Akademik rapora bu tablo "planlanan → uygulanan" sapması olarak
  girmelidir.
