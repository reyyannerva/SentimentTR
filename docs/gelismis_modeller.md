# İleri Modeller: Sıralı, Anlamsal, Hibrit ve Aşırı Uyum Analizi (G09.1)

Tüm sayılar `reports/metrics/advanced_experiments.json` ve `advanced_comparison.csv` dosyalarından
alınmıştır. Değerlendirme yalnızca **validation** bölümünde yapılmıştır; test metinleri okunmamıştır.
G08 ve G09 sonuçları ile artefaktları değiştirilmemiştir.

## Yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m sentimenttr.advanced --phase benchmark   # 800 metinle hız/bellek ölçümü
.\.venv\Scripts\python.exe -m sentimenttr.advanced --phase encode      # train+validation gömme önbelleği
.\.venv\Scripts\python.exe -m sentimenttr.advanced --phase run         # deneyler, CV, öğrenme eğrileri, seçim
```

`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `TMP`/`TEMP` ve diğer önbellekler süreç düzeyinde proje içine (D:) yönlendirilir.
Gerçek süreler şöyledir:

| Faz | Süre |
|---|---|
| Kodlama | 988 sn |
| Deney koşusu | 1.844 sn |

## Uygulanan yöntemler

| Grup | Yöntem | Not |
|---|---|---|
| ORD | Kümülatif sıralı model: iki LR sınırı, P(y>Olumsuz) ve P(y>Nötr) | Çelişen sınırlar kırpılır; çelişki oranı raporlanır |
| ORD | Hiyerarşik model: önce Nötr ↔ kutuplu, sonra Olumsuz ↔ Olumlu | Yalnızca kutuplu eğitim örnekleriyle ikinci aşama |
| ORD | Beş yıldız LR → 1–2 / 3 / 4–5 olasılık toplamı | Yıldız yalnızca **hedef**, hiçbir zaman girdi değil |
| REG | Daha güçlü L2 (C=0,25) ve daha az özellik (`min_df=3`: 484 bin → 171 bin özellik) | Aşırı uyum azaltma |
| SEM | Dondurulmuş `intfloat/multilingual-e5-small` gömmeleri + LR; MLP (erken durdurma + L2 ağırlık çürümesi) | Ölçekleyici yalnızca eğitimde fit edilir |
| FUS | Özellik düzeyi füzyon (seyrek TF-IDF + ölçeklenmiş gömme) ve skor düzeyi füzyon | Füzyon ağırlığı yalnızca eğitim OOF ile seçildi |

### Anlamsal modelin kaynağı

| Alan | Değer |
|---|---|
| Model | `intfloat/multilingual-e5-small`, revizyon `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Lisans | MIT |
| Mimari | 12 katman, 384 boyut, ~118 M parametre, ~470 MB |
| Kullanım | Dondurulmuş; `"query: "` öneki, ortalama havuzlama, L2 normalizasyon, en fazla 128 token |
| Amaç | Genel amaçlı çok dilli metin gömmesi; Türkçe destekler |
| Eğitim verisi | Web metin çiftleri ve halka açık geri getirme/NLI veri setleri |

Duygu sınıflandırıcısı değildir. Trendyol verisiyle eğitildiğine dair bir bilgi yoktur; ancak
eğitim verisinin tamamı bağımsız olarak doğrulanamaz.

Seçilmeyen alternatifler:
- **BERTurk:** Cümle düzeyinde eğitilmediği için dondurulmuş haliyle daha az uygun.
- **FastText cc.tr:** Yaklaşık 7 GB, çok büyük.

### Donanım ölçümü

CPU: i9-13900H, 8 iş parçacığı, GPU yok.

| Ölçüm | Değer |
|---|---|
| Model yükleme | 35,5 sn (ilk indirme dahil) |
| RSS artışı | +535 MiB (tepe 910 MiB) |
| 800 metinlik ölçümde hız | 196,7 metin/sn (tahmini tam süre 7,7 dk) |
| Gerçek tam kodlama hızı | train 96, validation 76 metin/sn |
| Toplam kodlama süresi | 988 sn |
| Önbellek | 133 MB, D:'de |

Gerçek kodlama, ölçümdeki hızın altında kaldı; aynı anda başka süreçler çalışıyordu.
Tam kodlama uygulanabilir bulundu.

## Sonuçlar (validation, n = 15.949)

| Aday | Yöntem | Acc | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Train Macro-F1 | Açık |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G09-049 | G09 sözcüksel topluluk (referans) | 0,9082 | 0,6532 | 0,675 | 0,327 | 0,958 | 0,835 | 0,182 |
| G09-050 | G09-049 + ofset (G09 seçimi) | 0,8971 | 0,6522 | 0,667 | 0,338 | 0,952 | 0,825 | 0,172 |
| G091-001 | Kümülatif sıralı, üs 0,5 | 0,9172 | 0,6150 | 0,653 | 0,228 | 0,963 | 0,744 | 0,129 |
| G091-002 | Hiyerarşik, üs 0,5 | 0,9045 | 0,6341 | 0,609 | 0,335 | 0,958 | 0,797 | 0,163 |
| G091-003 | Beş yıldız, üs 0,5 | 0,9204 | 0,6350 | 0,674 | 0,267 | 0,963 | 0,845 | 0,210 |
| G091-004 | Kümülatif sıralı, üs 1 | 0,8834 | 0,5786 | 0,577 | 0,212 | 0,947 | 0,681 | 0,103 |
| G091-005 | Hiyerarşik, üs 1 | 0,8287 | 0,5453 | 0,420 | 0,296 | 0,920 | 0,643 | 0,098 |
| G091-006 | Beş yıldız, üs 1 | 0,8974 | 0,6267 | 0,634 | 0,294 | 0,952 | 0,863 | 0,236 |
| G091-007 | LR C=0,25 (daha güçlü L2) | 0,9120 | 0,6419 | 0,674 | 0,292 | 0,959 | 0,759 | 0,117 |
| G091-008 | `min_df=3` + LR | 0,9120 | 0,6517 | 0,681 | 0,315 | 0,959 | 0,852 | 0,200 |
| G091-009 | `min_df=3` + SVC | 0,9025 | 0,6541 | 0,675 | 0,333 | 0,955 | 0,793 | 0,139 |
| **G091-010** | **`min_df=3` + LR+SVC topluluğu** | 0,9083 | **0,6571** | **0,681** | 0,332 | 0,958 | 0,822 | 0,165 |
| G091-011 | e5 + LR (C=0,1, üs 0,5) | 0,8893 | 0,6034 | 0,595 | 0,268 | 0,947 | 0,622 | 0,019 |
| G091-012 | e5 + LR (C=1, üs 0,5) | 0,8855 | 0,6061 | 0,588 | 0,285 | 0,945 | 0,629 | 0,023 |
| G091-013 | e5 + LR (C=0,1, üs 1) | 0,7835 | 0,5475 | 0,519 | 0,242 | 0,882 | 0,564 | 0,017 |
| G091-014 | e5 + LR (C=1, üs 1) | 0,7851 | 0,5496 | 0,521 | 0,245 | 0,883 | 0,569 | 0,020 |
| G091-015 | e5 + MLP (erken durdurma 19 epoch, ağırlıksız) | 0,9175 | 0,5765 | 0,620 | 0,149 | 0,961 | 0,654 | 0,077 |
| G091-016 | Özellik füzyonu (e5×0,5) + SVC | 0,8989 | 0,6498 | 0,662 | 0,334 | 0,954 | 0,793 | 0,144 |
| G091-017 | Özellik füzyonu (e5×1) + SVC | 0,8959 | 0,6442 | 0,652 | 0,328 | 0,952 | 0,787 | 0,143 |
| G091-018 | Özellik füzyonu (e5×1) + LR | 0,9105 | 0,6497 | 0,672 | 0,317 | 0,960 | 0,859 | 0,209 |
| G091-019 | Skor füzyonu G09-049 + e5 LR (w=0,2) | **0,9095** | 0,6568 | 0,680 | 0,332 | **0,959** | 0,813 | 0,157 |

- **Sıralı sınır çelişkisi:** Üs 0,5'te %9,0 / %9,5, üs 1'de %16,1 / %16,5 (train / validation).
- **Beş yıldız modeli:** Tam yıldız doğruluğu 0,792; ortalama mutlak yıldız hatası 0,291 (üs 0,5).

## Grup-ayrık 3 katlı CV (yalnızca train)

Her katta TF-IDF, gömme ölçekleyici, sınıf ağırlıkları ve modeller yeniden fit edildi.

| Aday | Katlar | Ortalama ± std | Kat-eğitim ortalaması | CV açığı |
|---|---|---:|---:|---:|
| G09-049 yapılandırması | 0,6523 / 0,6462 / 0,6509 | 0,6498 ± 0,0032 | 0,846 | 0,196 |
| G091-010 | 0,6529 / 0,6446 / 0,6529 | 0,6501 ± 0,0048 | 0,835 | 0,184 |
| G091-009 | 0,6517 / 0,6469 / 0,6534 | 0,6507 ± 0,0033 | 0,805 | 0,155 |
| G091-012 (e5) | 0,5970 / 0,6082 / 0,6064 | 0,6039 ± 0,0060 | 0,633 | 0,029 |
| G091-019 (skor füzyonu) | 0,6526 / 0,6555 / 0,6550 | **0,6544 ± 0,0015** | – | – |

Skor füzyonu için OOF Macro-F1 değerleri, anlamsal ağırlık w'ye göre:

| w | 0 | 0,1 | 0,2 | 0,3 | 0,5 | 1,0 |
|---|---:|---:|---:|---:|---:|---:|
| OOF Macro-F1 | 0,6498 | 0,6530 | **0,6544** | 0,6529 | 0,6467 | 0,6039 |

## Aşırı uyum analizi

**Öğrenme eğrileri.** Eğitim içinde grup-ayrık ölçüldü. Sabit bir held-out kat (24.803 kayıt) kullanıldı; geri kalan
gruplardan sınıf katmanlı alt kümeler alındı. Her alt kümede TF-IDF ve ölçekleyici yeniden fit edildi.

| Model | Eğitim oranı | %10 | %25 | %50 | %100 |
|---|---|---:|---:|---:|---:|
| G09-049 yapılandırması | train / held-out | 0,936 / 0,552 | 0,890 / 0,608 | 0,869 / 0,628 | 0,846 / 0,652 |
| G091-010 | train / held-out | 0,917 / 0,565 | 0,878 / 0,613 | 0,856 / 0,631 | 0,834 / 0,653 |
| e5 + LR | train / held-out | 0,691 / 0,585 | 0,651 / 0,587 | 0,648 / 0,600 | 0,633 / 0,597 |

Açık, eğitim verisi arttıkça daralıyor:
- **G09-049:** 0,384 → 0,194.
- **G091-010:** 0,353 → 0,181.

Held-out performansı her adımda arttı ve henüz doyuma ulaşmadı. Daha fazla etiketli veri sözcüksel modellere
fayda sağlayacaktır. e5 modelinin açığı küçük (0,036), ancak tavanı düşük (~0,60). Bu, düşük kapasiteli bir
modelin yetersiz uyumu (underfitting) anlamına gelir.

**Açığın nedenleri** (ölçümlere göre):
1. **Yüksek boyutlu seyrek özelliklerle ezberleme.** Özellikleri `min_df=3` ile 484 binden 171 bine indirmek açığı 0,182'den 0,165'e
   düşürürken validation'ı da biraz artırdı (0,6532 → 0,6571).
2. **Güçlü L2 düzenlileştirme.** Açığı 0,117'ye indirdi, ancak validation'ı düşürdü (0,6419). Bu yetersiz uyumdur.
3. **Etiket gürültüsü ve belirsizlik.** Aynı metne sahip gruplardan kaynaklanan doğruluk tavanı 0,9956; tek başına açıklayıcı değil.
   Asıl belirsizlik, Nötr metinlerin dilsel olarak çoğunlukla kutuplu olmasından geliyor:
   - Validation'da duygu çelişkili gruplardaki 686 kayıtta Macro-F1 0,529, diğer 15.263 kayıtta 0,657 (G091-010).
   - Nötr sınıfı için train F1 0,64'e karşı validation F1 0,33. En büyük açık bu sınıfta.

**Sonuç:** Açık, ölçülebilir ölçüde azaltıldı. Validation'da 0,182'den 0,165'e, CV'de 0,196'dan 0,184'e düştü. Skor füzyonunda 0,157, G091-009'da 0,139.
Ancak **0,05'in altına indirilemedi**. 0,05 altındaki tek modeller anlamsal LR modelleri; bunlar performanstan ödün veren,
yetersiz uyum gösteren modellerdir ve seçilmediler. **Aşırı uyum giderilmiş değildir.** Validation ve CV sonuçlarının kararlı
olması (std ≤ 0,005), açığın ezberleme kaynaklı olduğunu ve genelleme kestiriminin tutarlı olduğunu gösteriyor.

**Uygulanamayanlar:** Dropout yalnızca sinir ağı eğitiminde anlamlıdır ve scikit-learn MLP desteklemez. MLP'de erken
durdurma ve L2 ağırlık çürümesi kullanıldı. MLP'nin iç erken durdurma payı rastgele ayrıldı, grup-ayrık değildi.
Transformer ince ayarı yapılmadı.

## Seçim

Önceden tanımlı G09 kuralı kullanıldı: en yüksek validation Macro-F1; 0,005 içindekiler arasında Nötr+Olumsuz F1 toplamı,
ardından train–validation açığı.

**Seçilen: G091-010.**
- **Temsil:** `word_df3` (kelime 1–2 gram, `min_df=3`, 45.487 özellik) × 0,5 ile `char_df3` (karakter 3–5 gram, `min_df=3`, 125.175 özellik) × 1. Toplam 170.662 özellik.
- **Model:** LR (C=1, ağırlık üssü 0,5) ve LinearSVC (C=0,05, üs 1,25) skor topluluğu. Ofset yok.
- **Validation sonuçları:**

| Sınıf | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Olumsuz | 0,6512 | 0,7136 | 0,6810 | 887 |
| Nötr | 0,3046 | 0,3656 | 0,3324 | 774 |
| Olumlu | 0,9660 | 0,9498 | 0,9579 | 14.288 |

Accuracy 0,9083 · Macro-F1 0,6571 · Weighted-F1 0,9121.

Karışıklık matrisi (satırlar gerçek sınıf): `[[633, 119, 135], [149, 283, 342], [190, 527, 13571]]`.

**G091-019 skor füzyonu ile karşılaştırma.** Validation'da pratikte eşitler (0,6568), skor füzyonunun CV ortalaması daha yüksek (0,6544'e karşı 0,6501)
ve açığı daha küçük (0,157). Ancak:
- Torch ve transformers gerektiriyor.
- Tahmin başına kodlayıcı çalıştırmak gerekiyor.
- Kazanç, iki ölçütte de tolerans içinde.

G091-010 daha basit ve hızlı; üretim için bu tercih edildi. Skor füzyonu güçlü bir alternatif olarak kayıtlıdır.

## Üretim paketi

`artifacts/models/g091/sentimenttr_model.joblib` (9,1 MB, Git dışında):
- Yükleme 0,47 sn; tek tahmin medyan 5,7 ms.
- Torch gerektirmiyor.
- Güvenilirlik kalibrasyonu yalnızca eğitim OOF tahminleriyle fit edildi. Validation'da ECE 0,0093, Brier 0,064.

| Güven düzeyi | Validation payı | Gözlenen doğruluk |
|---|---:|---:|
| Yüksek | %80,0 | 0,971 |
| Orta | %11,4 | 0,756 |
| Düşük | %8,6 | 0,528 |

Sentetik duman testlerinde açık olumlu, olumsuz, olumsuzlama, gayriresmî yazım ve emoji örnekleri doğru sınıflandı.
Boş, yalnızca boşluk ve metin olmayan girdiler açık mesajla reddedildi. Bu testler gerçek doğruluğun kanıtı değildir.

## Sınırlamalar ve öneriler

- **İddialı hedefler karşılanmadı:** Macro-F1 ≥ 0,70, Nötr F1 ≥ 0,40, Olumsuz F1 ≥ 0,70, açık < 0,05. En iyi Macro-F1 0,657.
- **Validation iyimserliği:** Validation, G08–G09.1 boyunca 75'ten fazla yapılandırmanın seçiminde kullanıldı. Skorlar hafif iyimser olabilir.
- **Ordinal ve hiyerarşik modeller doğrudan 3 sınıflı modeli geçmedi.** Hiyerarşik model Nötr F1'i biraz artırırken Olumsuz F1'i düşürdü.
  Beş yıldız modeli accuracy'yi artırdı (0,920), Nötr'ü düşürdü.
- **Dondurulmuş genel amaçlı gömmeler** tek başına zayıf (0,606) ve TF-IDF ile füzyonda yalnızca küçük bir katkı sağladı (+0,004).
- **GPU'da ince ayar** (Colab vb.) bağlamsal Nötr ayrımı için bilimsel olarak gerekçelendirilebilir. Ancak etiket belirsizliği nedeniyle
  büyük bir sıçrama garanti değildir. Veri yükleme kullanıcı onayı gerektirir.
- **Disk:** C: sürücüsü bu projeden bağımsız nedenlerle doldu. Son 6 saatte C:'ye yazılan büyük dosyalar:
  - Ollama otomatik güncelleme yükleyicisi: 1,95 GB.
  - Windows Update indirmeleri: ≈ 1 GB.
  - Güvenlik yazılımı veritabanları: ≈ 0,2 GB.

  Proje tarafında `sentimenttr.storage_boot` kancası (`.pth` + `pip.ini`) sanal ortamdaki her Python sürecinin TEMP, pip, HF, Torch,
  joblib ve bytecode yollarını D:'ye yönlendirir. pytest geçici dizini `.tmp/pytest` altındadır. Çalışma anında çözümlenen yollar
  doğrulandı. Sayfa dosyası D:'dedir.
