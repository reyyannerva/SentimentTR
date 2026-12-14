# Model dosyaları: edinme, doğrulama ve yerleştirme

Model ağırlıkları boyut ve lisans nedeniyle Git deposunda **bulunmaz**. Bu belge, yeni bir klonda uygulamanın hangi
koşulda hangi modelle çalıştığını ve modellerin nasıl yerleştirileceğini açıklar.

## 1. Gerekli dosyalar

| Model | Klasör | Gerekli dosyalar | Boyut | Rolü |
|---|---|---|---:|---|
| **G092-T02** (nihai, BERTurk) | `artifacts/models/g092/T02/` | `model/model.safetensors`, `model/config.json`, `tokenizer/` (4 dosya), `training_config.json`, `label_map.json`, `reliability_calibrator.joblib` | ≈ 424 MB | Uygulamanın varsayılan modeli |
| G091-010 (hafif klasik model) | `artifacts/models/g091/` | `sentimenttr_model.joblib` | ≈ 9 MB | T02 yoksa kullanılan yedek; teslim paketinde yok |
| G21-MT (deneysel 1–5 yıldız) | `artifacts/models/g21/G21-MT/` | model klasörü ve `logits*.npy` | ≈ 424 MB | İsteğe bağlı; yoksa yıldız tahmini gizlenir |

Her dosyanın SHA-256 özeti `reports/metrics/final_model_registry.json` içindedir (T02 için 9 dosya, G091 için 1 dosya).
Uygulama bir modeli yüklemeden önce bu özetleri denetler. Özet uyuşmazsa model **yüklenmez**.

## 2. Model yokken uygulamanın davranışı

Yükleme sırası `src/sentimenttr/app/services.py` dosyasındadır:

1. **T02 varsa ve özetleri uyuyorsa:** nihai model kullanılır. Ekranda test Macro-F1 0,6773 gösterilir.
2. **T02 yok, G091 varsa:** hafif model açılır. Uygulama "Belgelenmiş hafif alternatif model (G091-010) kullanılıyor"
   uyarısını verir ve **bu modelin kendi** başarımını gösterir: validation 0,657, test 0,652. T02'nin sonuçları bu
   modele atfedilmez.
3. **İkisi de yoksa:** tahmin sayfaları devre dışı kalır. Genel Bakış, Model Laboratuvarı ve Sistem sayfaları kayıtlı
   metriklerle çalışır. Veritabanı yoksa ürün analitiği de sınırlı çalışır.

`start_sentimenttr.bat` bu durumları açılışta ayrıca yazdırır.

## 3. Teslim yolu

| Seçenek | Durum |
|---|---|
| **Akademik teslim paketi** (`SentimentTR_T02_model.zip`, ≈ 392 MiB) | **Kullanılan yol.** Paket yalnız T02'nin 9 kayıtlı dosyasını içerir ve öğretim elemanına ders kanalıyla ayrıca verilir. BERTurk temel modeli MIT lisanslıdır |
| Herkese açık indirme bağlantısı | Kullanılmıyor. Ağırlıklar GitHub'a veya başka bir platforma yüklenmemiştir |
| Yeniden eğitim | Yedek yol (§5) |

Hafif yedek model (G091) pakete **dahil değildir**. TF-IDF sözlüğü yorumlardan çıkarılmış kısa kelime ve karakter
parçaları içerdiği için yerelde tutulur. T02 uygulamayı tek başına çalıştırır.

## 4. Yerleştirme ve doğrulama

Paketin yanında, zip'in ve içindeki 9 dosyanın SHA-256 özetlerini içeren `SHA256SUMS.txt` bulunur. Zip içindeki
yollar depo köküne göredir:

```powershell
Get-FileHash SentimentTR_T02_model.zip -Algorithm SHA256        # SHA256SUMS.txt ile karşılaştırın
Expand-Archive SentimentTR_T02_model.zip -DestinationPath .     # depo kökünde; artifacts\models\g092\T02\ oluşur
.\.venv\Scripts\python.exe scripts\model_dogrula.py             # 9 dosyanın SHA-256 doğrulaması
start_sentimenttr.bat                                            # "[OK] Nihai model bulundu" görülmelidir
```

Sistem ve Güvenilirlik sayfasındaki "çalışma zamanı tanılaması" bölümü, etkin modeli ve özet doğrulamasının
sonucunu gösterir. Ürün analitiği ve veri sayfaları için ayrıca veritabanı gerekir (README §8).

## 5. Yeniden eğitim

1. Veriyi hazırlayın: README → "Veri setinin edinilmesi".
2. Colab dışa aktarımı: `python -m sentimenttr.transformer_integration --export`.
3. Colab'da `notebooks/03_berturk_gpu_egitimi.ipynb` defterini T4 GPU ile çalıştırın. Ayrıntılar
   `docs/transformer_colab.md` içindedir. T02 ayarları: `max_length = 72`, lr 2e-5, batch 32, 3 epoch,
   √ ters frekans sınıf ağırlığı.
4. Sonuç zip'ini içe aktarın: `python -m sentimenttr.transformer_integration --import <zip>`.

Yeniden eğitilen modelin özetleri kayıttakinden farklı olacağı için uygulama onu "dondurulmuş T02" olarak
yüklemez. Kayıtlı test sonuçları (0,6773) yeni modele ait değildir.
