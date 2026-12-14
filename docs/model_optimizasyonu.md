# Model Optimizasyonu ve Doğrulama Tabanlı Seçim (G09)

Tüm sayılar `reports/metrics/optimization_experiments.json`, `optimization_comparison.csv`
ve `selected_model.json` dosyalarından alınmıştır. Değerlendirme yalnızca **validation**
bölümünde yapılmıştır; test bölümünün metinleri okunmamıştır. G08 sonuçları
(`baseline_experiments.json`) değiştirilmeden referans olarak korunmuştur.

## Yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.optimization
```

Komut, dondurulmuş bölmenin fingerprint'ini doğrular. G08 vektörleştiricilerini ve modellerini
yeniden fit etmeden yükler. Geçici dosya ve önbellekleri (`TMP`, `TEMP`, `JOBLIB_TEMP_FOLDER`,
`PIP_CACHE_DIR`, `MPLCONFIGDIR`, `PYTHONPYCACHEPREFIX`) süreç düzeyinde proje içindeki
`.tmp/` dizinine yönlendirir. Gerçek süre: 1.173 sn (≈ 19,5 dk).

## Yöntem: aşamalı ve sınırlı arama

Seçim kuralları kodda önceden tanımlıdır; aşamalar arasında elle müdahale yapılmamıştır.

| Aşama | İçerik | Aday |
|---|---|---:|
| G08 referans | E01, E02, E04, E05 diskten yüklendi (yeniden eğitilmedi) | 4 |
| S1 | LinearSVC (kelime/karakter/birleşik, dengeli/dengesiz), birleşik LR, MNB α∈{0,01; 0,1; 0,5}, ComplementNB α∈{0,1; 0,5; 1} | 17 |
| S2 | Kelime 1–3 gram, kelime `min_df=1`, `char_wb` 2–5; kelime/karakter ağırlıkları {1:1; 1:0,5; 0,5:1} | 6 |
| S3 | Seçilen temsilde SVC: C∈{0,1; 0,25; 0,5; 1} × ağırlık üssü∈{0,5; 0,75; 1}; LR: C∈{1; 2; 4} × üs∈{0,5; 0,75} | 17 |
| S3b | Izgara sınırı uzatması (SVC C=0,05/0,025, üs 1,25; LR C=0,5, üs 0,25) | 5 |
| S4 | NB-SVM (3), LR+SVC skor topluluğu (1) | 4 |
| S5/S6 | İlk iki aday için eğitim içi grup-ayrık 3 katlı CV; OOF tabanlı ofsetli kural (2) | 2 |
| **Toplam** | | **51 G09 adayı + 4 referans** |

- **Sınıf ağırlıkları:** `(n / (3·n_c)) ** üs`; yalnızca eğitim frekanslarından hesaplanır. Üs 0 ağırlıksız, 1 tam dengeli (sklearn `balanced`) demektir.
- **Birleşik temsil:** `CombinedVectorizer`, ayrı ayrı fit edilmiş ve L2-normlu blokları sabit sırayla ve ağırlıklarla yatay olarak birleştirir (seyrek `float32`).
- **NB-SVM:** Log-sayım oranları yalnızca eğitimden hesaplanır; bire-karşı-hepsi LinearSVC kullanılır.
- **Skor topluluğu:** Her modelin skorları tek bir eğitim ortalaması/standart sapmasıyla ölçeklenip ortalanır; böylece her modelin kendi argmax kararı korunur. *İlk denemede sütun bazlı standartlaştırma argmax'ı bozmuş ve Macro-F1 0,379 vermişti. Bu yöntem hatası düzeltildi ve bütün koşu, düzeltilmiş kodla baştan yeniden üretildi.*
- **Yakınsama:** 51 adayın tamamı uyarısız yakınsadı; yeniden deneme hiç gerekmedi.

### Seçim politikası (sıralamadan önce tanımlandı)

1. En yüksek validation Macro-F1.
2. Bundan en fazla **0,005** geride kalan adaylar pratikte eşit sayılır. Aralarında sırasıyla şu ölçütlerle karar verilir: Nötr+Olumsuz F1 toplamı (yüksek olan), train–validation Macro-F1 açığı (düşük olan), çıkarım süresi (kısa olan), aday kimliği.
3. Nihai seçim yalnızca S5 grup-ayrık CV sağlamlık değerlendirmesinden geçen adaylar arasında yapılır.

Karar ofsetleri ve güvenilirlik kalibrasyonu **yalnızca eğitim bölümünün OOF skorlarıyla**
seçilir. Ofset ızgarası −1…+1, adım 0,1'dir. Validation bu adımlarda yalnızca ölçüm için kullanılır.

## Öne çıkan sonuçlar (validation)

| Aday | Yapılandırma | Accuracy | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Train Macro-F1 | Olumlu→Nötr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E00 | Çoğunluk tabanı | 0,8959 | 0,3150 | 0,000 | 0,000 | 0,945 | – | 0 |
| E02 | G08 lideri: kelime + dengeli LR | 0,8560 | 0,6171 | 0,641 | 0,283 | 0,928 | 0,790 | 1.343 |
| G09-002 | kelime + dengeli SVC (C=1) | 0,9086 | 0,6332 | 0,648 | 0,293 | 0,958 | 0,944 | – |
| G09-023 | birleşik (kelime_df1×0,5 + karakter) + dengeli SVC (C=1) | 0,9127 | 0,6394 | 0,648 | 0,310 | 0,960 | 0,958 | – |
| G09-026 | aynı temsil, SVC C=0,1, üs 1 | 0,9123 | 0,6474 | 0,672 | 0,310 | 0,960 | 0,848 | 410 |
| G09-035 | aynı temsil, LR C=1, üs 0,5 | 0,9115 | 0,6466 | 0,673 | 0,307 | 0,959 | 0,867 | 430 |
| G09-043 | aynı temsil, SVC C=0,05, üs 1,25 | 0,9023 | 0,6503 | 0,670 | 0,326 | 0,955 | 0,804 | 602 |
| G09-049 | LR (G09-035) + SVC (G09-043) topluluğu | 0,9082 | **0,6532** | 0,675 | 0,327 | 0,958 | 0,835 | 510 |
| **G09-050** | **G09-049 + OOF ofseti (Nötr +0,2)** | 0,8971 | 0,6522 | 0,667 | **0,338** | 0,952 | 0,825 | 754 |

Diğer bulgular:

- **MNB/ComplementNB:** Düşük α ile belirgin şekilde iyileşti (MNB α=0,01: 0,6147; CNB α=0,5: 0,6178), ancak doğrusal modellerin gerisinde kaldı.
- **NB-SVM:** ≤ 0,611 ile genel olarak daha zayıf.
- **Özellik alternatifleri:** Kelime `min_df=1`, boş eğitim vektörlerini 102'den 0'a indirdi ve tek başına en iyi kelime temsiliydi (0,6344). Kelime 1–3 gram (0,6281) ve `char_wb` 2–5 (0,6219) ise iyileşme sağlamadı.

## Seçilen yapılandırma: G09-050 (donduruldu)

- **Gerekçe:** G09-049 (0,6532) ile G09-050 (0,6522) arasındaki fark tolerans içinde (0,001). Önceden tanımlı kurala göre Nötr+Olumsuz F1 toplamı daha yüksek olan G09-050 seçildi (1,005'e karşı 1,002).
- **Not:** OOF ofseti eğitimde Macro-F1'i 0,6498'den 0,6542'ye çıkardı, ancak validation'da net bir kazanç sağlamadı. Accuracy'yi 0,908'den 0,897'ye düşürdü ve Olumlu→Nötr hatalarını 510'dan 754'e çıkardı.
- **Temsil:** `word_df1` (kelime 1–2 gram, `min_df=1`, 321.255 özellik) × 0,5 ile `char` (3–5 gram, `min_df=2`, 162.561 özellik) × 1,0 birleştirildi. Toplam 483.816 özellik.
- **Üye 1:** LogisticRegression, C=1,0, lbfgs, üs 0,5. Ağırlıklar: Olumsuz 2,4503 · Nötr 2,6212 · Olumlu 0,6099.
- **Üye 2:** LinearSVC, C=0,05, üs 1,25. Ağırlıklar: Olumsuz 9,3986 · Nötr 11,1236 · Olumlu 0,2906.
- **Karar kuralı:** `argmax(ortalama standart skor + ofset)`. Ofsetler: Olumsuz 0, Nötr +0,2, Olumlu 0.

| Sınıf | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Olumsuz | 0,6824 | 0,6516 | 0,6667 | 887 |
| Nötr | 0,2702 | 0,4496 | 0,3375 | 774 |
| Olumlu | 0,9687 | 0,9366 | 0,9524 | 14.288 |

Accuracy 0,8971 · Macro-F1 0,6522 · Weighted-F1 0,9067.

Karışıklık matrisi (satır gerçek, sütun tahmin; sıra Olumsuz, Nötr, Olumlu):
`[[578, 186, 123], [117, 348, 309], [152, 754, 13382]]`.

E02'ye göre Macro-F1 +0,0351 (göreli +%5,69), Nötr F1 +0,0547 ve Olumsuz F1 +0,0261 arttı. Olumlu→Nötr hataları 1.343'ten 754'e indi.

## Aşırı uyum ve sağlamlık değerlendirmesi

- **Train–validation açığı:** Seçilen model için Macro-F1'de 0,172, accuracy'de 0,046. En büyük açık Nötr F1'de (0,295).
- **Açığın kaynağı:** Bu açık çoğunlukla, yüksek boyutlu TF-IDF'te eğitim örneklerinin ezberlenmesinden geliyor. Daha güçlü düzenlileştirme açığı daraltıyor ama validation performansını da düşürüyor: SVC C=1'de train 0,958 / validation 0,639; C=0,05'te 0,796 / 0,650; C=0,025'te 0,746 / 0,637.
- **Seçilen düzenlileştirme düzeyi:** Validation zirvesi orta düzey düzenlileştirmede.
- **Grup-ayrık 3 katlı CV:** Eğitim bölümü içinde yapıldı. Her katta TF-IDF, sınıf ağırlıkları ve modeller yeniden fit edildi; `text_group_id` sızıntısı sıfır.
  - G09-049: katlar 0,6523 / 0,6462 / 0,6509 → **0,6498 ± 0,0032**. Sınıf F1 ortalama ± std: Olumsuz 0,674 ± 0,007; Nötr 0,315 ± 0,016; Olumlu 0,960 ± 0,001.
  - G09-043: 0,6508 / 0,6487 / 0,6526 → **0,6507 ± 0,0019**.
  - CV ortalamaları validation sonuçlarıyla (0,650–0,653) uyumlu. Bu yüzden seçimin tek bir validation şansına dayanmadığı, kararlı olduğu görülüyor.
- **Validation iyimserliği:** Validation hem G08'de hem G09'da 55 yapılandırmanın seçiminde kullanıldı. Bu nedenle validation skorları hafifçe iyimser olabilir. Bağımsız tahmin G10'daki dondurulmuş test değerlendirmesiyle elde edilecek.

## Güven gösterimi

- **Skorların anlamı:** SVC marjları ve topluluk skorları olasılık değildir; yüzde olarak gösterilmez.
- **Tahmini güvenilirlik:** Karar marjından (ayarlı en yüksek iki skorun farkı) doğru tahmin olasılığına giden izotonik bir eşleme. Yalnızca eğitim OOF tahminleriyle fit edildi.
- **Validation kontrolü:** ECE 0,0063 · Brier 0,0711 · ortalama tahmin 0,903'e karşı gözlenen accuracy 0,897.
- **Düzeyler:**

| Düzey | Tanım | Validation payı | Gözlenen doğruluk |
|---|---|---:|---:|
| Yüksek | ≥ 0,85 | %79,5 | 0,964 |
| Orta | ≥ 0,65 | %10,7 | 0,733 |
| Düşük | < 0,65 veya sözlükte tanınan ifade yok | %9,9 | 0,537 |

## Üretim çıkarım paketi

`artifacts/models/g09/sentimenttr_model.joblib` (24,1 MB, Git dışında). İçeriği:

- `SentimentModel` sınıfı
- G04 ön işleme
- Fit edilmiş iki vektörleştirici (sabit blok sırası ve ağırlıklarla)
- Topluluk modeli ve ofsetler
- Güvenilirlik eşlemesi
- Fingerprint'leri içeren metaveri

Doğrulama ve performans:

- Paket, aramadaki modelin validation tahminlerini birebir yeniden üretiyor. Kaydet → yükle sonrasında da tahminler aynı kaldı.
- Yükleme 0,86 sn sürüyor. Tek tahmin medyan 6,9 ms, 15.949 kayıtlık toplu tahmin 1,46 sn.

Kullanım:

```python
from sentimenttr.inference import SentimentModel
model = SentimentModel.load()
model.predict(["Ürün harika, çok memnun kaldım!"])
```

Geçersiz girdiler (boş metin, yalnızca boşluk, metin olmayan değer, 5.000 karakterden uzun metin) açık bir hata mesajıyla döner. Hiçbir tanınan özellik içermeyen metinler "Düşük" güven ve uyarıyla işaretlenir.

**Sentetik duman testleri** (gerçek dünya doğruluğu kanıtı değildir):

| Örnek | Tahmin | Güven |
|---|---|---|
| Açıkça olumlu | Olumlu | Yüksek |
| Açıkça olumsuz | Olumsuz | Yüksek |
| "idare eder, ne çok iyi ne çok kötü" | Nötr | Orta |
| "Hiç beğenmedim, kumaşı kaliteli değil" | Olumsuz | Yüksek |
| "Fena değil, beklediğimden kötü çıkmadı" | Nötr | Düşük |
| "cok guzel yaaa bayildimmm" | Olumlu | Yüksek |
| "güzel" | Olumlu | Yüksek |
| "😍😍 süper" | Olumlu | Yüksek |
| "kargo geç geldi 😡" | Olumsuz | Düşük |
| Boş, yalnızca boşluk, `None` | geçersiz (mesajla) | – |

## Hedefler ve sınırlamalar

- **İddialı hedefler karşılanmadı:** Macro-F1 ≥ 0,70, accuracy ≥ 0,92, Nötr F1 ≥ 0,40, Olumsuz F1 ≥ 0,70, Olumlu F1 ≥ 0,96 hedeflerine ulaşılamadı. 51 aday boyunca birbirinden çok farklı aileler (LR, SVC, NB, NB-SVM, topluluk) ve temsiller ≈ 0,65 Macro-F1'de doyuma ulaştı.
- **Etiket belirsizliği bir tavan oluşturuyor:** Etiketler yıldız puanından türetilen zayıf denetim. Aynı metne sahip 310 grupta farklı duygu etiketleri bulunuyor. Nötr (3 yıldız) metinlerin önemli bir kısmı dilsel olarak olumlu ya da olumsuz. Bu durum, sözcüksel modeller için Nötr sınıfında bir tavan oluşturuyor.
- **Accuracy ile azınlık sınıfları arasındaki ödünleşim:** Accuracy hedefi (≥ 0,92) yalnızca azınlık sınıflarından ödün verilerek aşılabiliyor. Örneğin E01'de accuracy 0,921, ancak Macro-F1 0,600.
- **Ofsetin etkisi:** Ofset validation'da net kazanç sağlamadı. Ofsetsiz G09-049 seçilseydi Macro-F1 neredeyse aynı kalırdı ve Olumlu→Nötr hatası daha az olurdu (510). Seçim, önceden tanımlı kurala sadık kalmak için değiştirilmedi.
- **Yakın kopyalar:** Anlamca yakın kopyalar bölümler arasında kalabilir (bkz. veri ayrımı belgesi).
- **Bellek ve disk:** Sistem belleği büyük ölçüde başka uygulamalar tarafından kullanılıyordu. Windows sayfa dosyası (swap) C: üzerinde ve sistem düzeyinde yönetildiği için süreç içinden yönlendirilemedi. C: boş alanı koşu boyunca 0,16–3,8 GiB arasında dalgalandı. Proje çıktılarının tamamı D:'de.
