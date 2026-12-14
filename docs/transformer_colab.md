# G09.2 — BERTurk GPU İnce Ayarı (Colab) ve Yerel Entegrasyon

> **Durum:** T01 ve T02, kullanıcı onayıyla kullanıcının kendisi tarafından Colab'da (Tesla T4)
> çalıştırıldı. Paketler yerelde doğrulandı. Sonuçlar ve nihai seçim: [model_secimi.md](model_secimi.md).

## 1. Amaç ve kapsam

Bu adım, TF-IDF tabanlı en iyi model (G091-010, validation Macro-F1 0,6571) ile bağlamsal bir Transformer'ı
karşılaştırır. Kullanılan model `dbmdz/bert-base-turkish-cased`:

| Özellik | Değer |
|---|---|
| Lisans | MIT |
| Mimari | 12 katman, 768 gizli boyut |
| Parametre | ≈110 M |
| Sözlük | 32 k, büyük/küçük harf duyarlı |
| Ağırlık dosyası | `model.safetensors`, 445 MB |
| Ön eğitim verisi | 35 GB Türkçe metin |

Bu model hazır bir duygu sınıflandırıcısı değildir; bir dil modelidir ve SentimentTR verisiyle ince ayar
gerektirir.

| Deney | Tanım | Koşul |
|---|---|---|
| T01 | Standart 3 sınıflı ince ayar | Her zaman |
| T02 | Sınıf ağırlıklı ince ayar. Ağırlık = (n / (3·n_c))^0,5; yalnızca eğitim etiketlerinden hesaplanır | Her zaman |
| T03 | Beş yıldız yardımcı hedef: başlık 5 sınıf öğrenir, tahmin 3 sınıfa toplanır | `RUN_T03 = False`; yalnızca T01/T02 Nötr sınıfında belirgin ilerleme gösterirse açılır |
| T04 | Sözcüksel (G091-010) + BERTurk karar füzyonu. Ağırlık dev ayrımında seçilir | Yerelde; yalnızca BERTurk tek başına G091-010'a yakınsa veya farklı hatalar yapıyorsa |

## 2. Dışa aktarılan veri (en az bilgi ilkesi)

Dışa aktarım yerelde oluşturulur ve henüz hiçbir yere gönderilmemiştir:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.transformer_integration --export
```

- **Çıktı:** `data/export/sentimenttr_colab_v1.zip` (≈3,6 MB) ve yanındaki manifest dosyası. `data/export/`
  dizini Git dışındadır.
- **İçerik:** yalnızca train (74.409) ve validation (15.949) kayıtları. **Test kaydı yoktur**; bu hem kodda
  hem testlerde doğrulanır.

| Sütun | Anlamı | Rol |
|---|---|---|
| `split` | train / validation | Ayrım |
| `sample_index` | Bölüm içi sıra numarası | Logit hizalama; girdi değil |
| `text` | G04 `clean_text`; @kullanıcı adları ek olarak `<mention>` ile maskeli | **Tek tahmin girdisi** |
| `label`, `label_id` | Duygu etiketi | Hedef |
| `rating` | 1–5 yıldız | Yalnızca T03 yardımcı hedefi; asla girdi değil |
| `group` | `text_group_id`'nin ilk 16 hex karakteri | Yalnızca sızıntı önleme |
| `dev_holdout` | Train içi grup-ayrık erken durdurma ayrımı | Ayrım |

Dev ayrımının tanımı: StratifiedGroupKFold(10, karıştırmalı, seed 42) ilk katı. Toplam 7.441 kayıt
(413 / 361 / 6.667).

Dışa aktarıma **alınmayan** alanlar:

- `review_id`, kaynak satır numarası
- ürün adı
- ham yorum metni
- çelişki bayrakları
- test bölümü

**Gizlilik taraması.** Yalnızca toplu sayımlar tutulur ve manifest dosyasına yazılır:

- Artık e-posta, URL ve telefon kalıbı: 0.
- @kullanıcı adı: 89 adet; dışa aktarımda maskelendi. Bunlar mevcut maskeleme kuralları dışında kalıyordu.
- 8 veya daha uzun rakam dizisi: 1 kayıt (bir fiyat değeri).

Düzenli ifade maskelemesi sezgiseldir. Serbest metindeki ad-soyad, adres ve dolaylı tanımlayıcılar tespit
edilmez. **Tam anonimleştirme garanti edilmez.** Bu nedenle veriyi dışarı göndermek kullanıcının açık onayını
gerektirir.

## 3. GPU gereksinimleri (tahmini, ölçülmemiş)

| Kaynak | Beklenti |
|---|---|
| GPU | NVIDIA T4 (16 GB) yeterli; L4 veya A100 daha hızlı. Colab ücretsiz katmanı genellikle T4 sağlar |
| VRAM | Toplu boyut 32, fp16, MAX_LEN ≤ 128 ile ≈4–7 GB |
| Süre | T4'te deney başına ≈10–25 dk; T01+T02 birlikte ≈30–50 dk (model indirme dahil). **Ölçülmemiş tahmin** |
| Colab diski | Model ≈0,5 GB + her paket ≈0,42 GB |
| İndirilecek | Deney başına bir zip, ≈420 MiB (fp32 safetensors) |

MAX_LEN, eğitim token uzunluklarının 99. yüzdeliğine göre belirlenir: 8'in katına yuvarlanır, üst sınır 256'dır.
Yerel CPU kuru çalıştırması için kullanılan küçük test tokenizer'ı p99 ≈ 58 verdi. BERTurk tokenizer'ı ile
değer farklı olacaktır.

## 4. Aşırı öğrenme denetimleri

| Ayar | Değer |
|---|---|
| Öğrenme oranı | 2e-5; %6 doğrusal ısınma, ardından doğrusal azalma |
| Ağırlık azaltma | 0,01 (bias ve LayerNorm hariç) |
| Dropout | 0,1 (gizli katman, dikkat, sınıflandırıcı) |
| Gradyan kırpma | 1,0 |
| Hesaplama | fp16 karışık hassasiyet |
| Epoch | En çok 3 |
| Değerlendirme sıklığı | Yarım epoch'ta bir |
| Erken durdurma | Dev Macro-F1 ardışık 2 değerlendirmede iyileşmezse durur |
| Kontrol noktası | En iyi kontrol noktası geri yüklenir |

- **Eğriler:** kayıp ve Macro-F1, sabit 5.000 kayıtlık eğitim örneklemi ile dev ayrımı için ayrı ayrı çizilir.
  Dev ayrımında sınıf bazında F1 de izlenir.
- **Genelleme açığı:** eğitim örneklemi Macro-F1 − validation Macro-F1.
- **Seed:** 42.
- **Seçim kuralı:** SentimentTR ile aynıdır. En yüksek dev Macro-F1 kazanır; 0,005 içindeki adaylar arasında
  Nötr+Olumsuz F1 toplamı yüksek olan seçilir. Validation yalnızca eğitim bittikten sonra raporlanır.

## 5. Kullanıcının yapması gereken adımlar (onaydan sonra)

1. `notebooks/03_berturk_gpu_egitimi.ipynb` dosyasını Google Colab'da açın (`Dosya → Not defteri yükle`).
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin.
3. `Çalışma zamanı → Tümünü çalıştır`.
   - 2. hücre paketleri kurar. Sürüm uyarısı çıkarsa çalışma zamanını yeniden başlatıp tekrar çalıştırın.
   - 4. hücre dosya seçmenizi ister. `<proje kökü>\data\export\sentimenttr_colab_v1.zip`
     dosyasını seçin. **Bu adım harici veri aktarımıdır.**
   - Defter dosya özetini, fingerprint'i, sınıf sayılarını ve test kaydı yokluğunu doğrular. Herhangi biri
     uyuşmazsa durur.
4. Son hücre zip paketlerini indirir. **Önemli:** C: sürücüsünde ≈60 MB boş alan var. Tarayıcının indirme
   konumunu D: olarak seçin, örneğin `<proje kökü>\.tmp\colab\`.
5. İndirme bittikten sonra `Çalışma zamanı → Çalışma zamanını sil` ile Colab sanal makinesini kapatın.
   Yüklediğiniz veri Drive'a kopyalanmadıysa bu işlemle silinir.
6. Yerelde içe aktarın ve doğrulayın:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.transformer_integration --import .tmp\colab\sentimenttr_g092_T01.zip
.\.venv\Scripts\python.exe -m sentimenttr.transformer_integration --evaluate artifacts\models\g092\T01
.\.venv\Scripts\python.exe -m sentimenttr.transformer_integration --fusion artifacts\models\g092\T01   # yalnızca gerekçeliyse
.\.venv\Scripts\python.exe -m sentimenttr.transformer_integration --compare
```

## 6. Yerel entegrasyon güvenceleri

`--import`:

- Paketin bölme fingerprint'i ve dışa aktarım CSV özeti yerel değerlerle eşleşmelidir.
- Etiket eşlemesi ve logit boyutları denetlenir.
- Yol geçişi içeren girişler (`..`) reddedilir.
- Pickle tabanlı `.bin`, `.pt` ve `.pkl` dosyaları reddedilir; yalnızca safetensors kabul edilir.

`--evaluate`:

- Metrikler, Colab raporuna güvenilmeden, logit'ler ve yerel etiketlerle yeniden hesaplanır.
- Güvenilirlik kalibratörü (izotonik) yalnızca dev ayrımı logit'leriyle fit edilir.
- 200 validation metninde CPU ile Colab logit'leri karşılaştırılır. Argmax uyumu ≥ %99 olmalıdır.
- CPU yükleme süresi ve tahmin gecikmesi ölçülür.

`TransformerSentimentModel`:

- Çıktı biçimi mevcut `SentimentModel` ile aynıdır (etiket, skorlar, marj, tahmini güvenilirlik, güven düzeyi).
  Geçersiz girdiler aynı biçimde reddedilir.
- CPU'da torch ve transformers gerektirir (`requirements-semantic.txt`).

`--fusion` (T04):

- G091-010 yapılandırması dev ayrımı dışındaki eğitim verisiyle yeniden eğitilir.
- Skorlar dev ayrımında standartlaştırılır ve füzyon ağırlığı dev ayrımında seçilir.
- Validation bir kez ölçülür.

`--compare`:

- G08, G09, G09.1 ve G09.2 satırlarından `reports/metrics/transformer_comparison.csv` ve
  `transformer_experiments.json` dosyalarını üretir.
- Gerçek BERTurk sonucu yoksa hiçbir dosya yazmaz.

ONNX veya nicemleme yalnızca CPU gecikmesi kabul edilemezse denenecektir. Denenirse tahmin eşitliği yeniden
ölçülecektir.

## 7. Yerel CPU kuru çalıştırması (yapıldı)

Defterin hücreleri yerelde, CPU üzerinde kuru çalıştırıldı:

- Küçük rastgele bir BERT kullanıldı (gizli boyut 16, 1 katman); ağırlık indirilmedi.
- Örneklem küçüktü: 800 fit, 200 dev, 200 validation kaydı.
- T01, T02 ve T03 eğitimi; erken durdurma; eğriler; seçim; paketleme; CPU/GPU eşitlik hücresi ve paket
  düzeninin `--import` beklentisiyle uyumu doğrulandı.

Bu çalıştırmanın metrikleri anlamsızdır (rastgele küçük model) ve hiçbir yerde raporlanmaz.
