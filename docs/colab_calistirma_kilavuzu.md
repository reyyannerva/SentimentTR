# G35 — Colab Çalıştırma, Kontrol Noktası / Devam ve Sonuç İçe Aktarma Kılavuzu

**Durum:**

- Defter ve paket hazır.
- Yerelde yalnızca küçük bir duman testi yapıldı ([`g35_duman_testi.json`](../reports/metrics/g35_duman_testi.json)).
- Colab'da **hiçbir GPU eğitimi yapılmadı**. Bu adımlar sizin hesabınızla ve sizin onayınızla yapılır.

## 0. Gerekenler

| Dosya | Konum (yerel proje) | Not |
|---|---|---|
| Defter | `notebooks/05_ileri_model_optimizasyonu_colab.ipynb` | Çıktısız; GPU yoksa ilk hücrede durur |
| Eğitim paketi | `data/export/sentimenttr_g35_colab_paketi.zip` (~4,4 MB) | Git dışı. Yalnızca train + validation; test yok |
| Paket manifesti | `data/export/sentimenttr_g35_colab_paketi.manifest.json` | ZIP SHA-256 burada; defterde de aynı değer gömülü |

**Paketin içeriği:**

- Onaylı CSV, bayt bayt aynı: 90.358 satır. Kimlik, ürün adı ve ham metin yok; @kullanıcı adları maskeli.
- Train için OOF gürültü sinyalleri.
- Gerekli en az kaynak kod, `requirements-colab.txt`, deney kayıt defteri, her dosyanın SHA-256'sı.

**Gizlilik ve lisans:**

- Paket oluşturulurken içerik yeniden taranır: test bölümü, yasak sütunlar, e-posta, kullanıcı yolu, gizli anahtar
  kalıbı.
- Düzenli ifade maskelemesi sezgiseldir. Serbest metindeki ad–soyad gibi dolaylı tanımlayıcılar tespit edilmeyebilir.
- Bu yüzden paketi **herkese açık paylaşmayın**; yalnızca kendi Colab oturumunuzda ve kendi Drive'ınızda kullanın.
- Veri setinin Kaggle lisans koşullarını yüklemeden önce kendiniz kontrol edin.

## 1. Adım adım

1. <https://colab.research.google.com> → `Dosya → Not defteri yükle` → defteri seçin.
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet`. Ücretli seçenek seçmeyin.
3. **(İsteğe bağlı, önerilir)** Uzun profillerde kontrol noktalarının kopmaya dayanması için Bölüm 3'te
   `DRIVE_KULLAN = True` yapın. Colab sizden Google Drive yetkisi ister; bu sizin kararınızdır.
4. Bölüm 2'yi çalıştırın. GPU adı ve belleği görünmeli. "GPU bulunamadı" yazarsa 2. adıma dönün.
5. Bölüm 3'ü çalıştırın. Dosya seçme kutusu açılınca paket ZIP'ini seçin. SHA-256 eşleşmezse defter durur: paketi ve
   defteri yeniden üretin.
6. Bölüm 4 veri bütünlüğünü denetler. Hata varsa durur.
7. Bölüm 5'te `PROFIL` seçin:
   - İlk çalıştırma: **`SMOKE_TEST`** (≈5–10 dk). Akışın Colab'da çalıştığını doğrular; skorları anlamsızdır.
   - Sonra **`QUICK_PILOT`** (≈1,5–2 sa).
   - Sonra **`PRIORITY_EXPERIMENTS`** (≈2,5–4 sa). Ücretsiz oturum sınırı nedeniyle `BUTCE_DK = 170` ile birkaç oturumda
     çalıştırın.
   - Ardından `FULL_TRAINING` ve `CONFIRMATION`.
8. Bölüm 6–7'deki hız ölçümü gerçek süreleri gösterir. Süreler bütçenizi aşıyorsa `SADECE = ["A01", "C05", "E01", "G01"]`
   gibi bir alt küme seçin; bunlar öncelik 1 deneyleridir.
9. Bölüm 8 eğitimi başlatır. Her 100 adımda kayıp ve hız, her değerlendirmede dev Macro-F1 ve Nötr F1 yazılır.
10. Bölüm 10–13 tabloları, şekilleri ve ön seçimi gösterir.
11. Bölüm 14 sonuç ZIP'ini indirir. Drive açıksa ZIP `MyDrive/SentimentTR_G35/` içine yazılır.

## 2. Kontrol noktası ve devam ettirme

**Ne kaydedilir (`<deney>/latest/`):**

- Model ağırlıkları (safetensors).
- Optimizer, scheduler ve GradScaler durumu.
- Python, NumPy, PyTorch ve CUDA rastgelelik durumları.
- Epok, epok içi parti sırası, adım, değerlendirme geçmişi, en iyi skor, sabır sayacı ve geçen süre.
- Yapılandırma ve **uyumluluk imzası** (eğitimi etkileyen her alan + veri parmak izi).

**Ne zaman kaydedilir:**

- Her 500 optimizer adımında.
- Süre bütçesi dolduğunda.
- Yazım atomiktir; yarım yazılmış kontrol noktası okunmaz.

**Saklama politikası:**

- Deney başına en çok iki ağırlık kopyası tutulur: `latest/` (devam için) ve `best/` (dev'de en iyi).
- Deney bitince `latest/` silinir. Drive dolmaz; bir BERT-base kopyası ≈ 440 MB.

**Devam senaryoları:**

| Durum | Yapılacak |
|---|---|
| Oturum açık, hücre durdu veya hata verdi | Bölüm 8'i yeniden çalıştırın. Tamamlananlar atlanır, yarım kalan deney kaldığı adımdan sürer |
| Oturum sıfırlandı, Drive açık | Bölüm 2 → 3 → 4 → 5'i çalıştırın, `PROFIL = "RESUME"` seçin, Bölüm 8'i çalıştırın |
| Oturum sıfırlandı, Drive kapalı | Yerel disk silinmiştir. Profili baştan çalıştırın veya Drive'ı açın |
| Yapılandırmayı değiştirdiniz | İmza değişir, devam **reddedilir** (sessizce uyumsuz devam yok). Yeni deney kimliği kullanın veya eski klasörü taşıyın |

**Yerelde doğrulandı (duman testi):**

- A01 küçük modeli 9. adımda bütçeyle kesildi ve devam ettirildi.
- Kesintisiz koşuyla validation logitleri arasındaki en büyük fark **0,0**: bit düzeyinde aynı.

## 3. Sonuçları yerel projeye alma

```powershell
.venv\Scripts\python.exe -m sentimenttr.research.result_import --zip "C:\Users\<siz>\Downloads\sentimenttr_g35_sonuclar_....zip"
```

**Bu komutun yaptıkları:**

1. ZIP'i `artifacts/models/g35/colab/<zaman>/` altına açar (Git dışı). Yol aşımı (`../`) içeren arşivleri reddeder.
2. Sonuç manifestindeki ve her deneyin `files.sha256.json` kaydındaki SHA-256'ları doğrular.
3. Veri parmak izini, `test_partition_accessed = false` bayrağını ve logit boyutlarını (dev 7.441, validation 15.949)
   denetler.
4. Metrikleri **yerel etiketlerle yeniden hesaplar** ve raporlananla karşılaştırır.
5. Tam veri deneyleri ve dev ağırlıklı topluluklarla önceden kaydedilmiş ölçütlere göre seçim yapar. Referans A01'dir;
   A01 yoksa yerel T02 logitleri kullanılır.
6. Sonucu `reports/metrics/g36_colab_sonuclari.json` dosyasına yazar. **Dağıtımdaki model değişmez.**

**Bir aday tüm ölçütleri geçerse (G36):**

- CPU gecikmesi ve RAM `scripts/measure_performance.py` ile ölçülür.
- Ardından doğrulanmış kayıt mekanizmasıyla (SHA-256 manifesti, tokenizer ve etiket eşlemesi denetimi) uygulamaya
  entegre edilir.
- G092-T02 geri dönüş modeli olarak korunur.
- Bu adım kullanıcı onayıyla ayrıca yapılır.

## 4. Sorun giderme

| Belirti | Çözüm |
|---|---|
| `CUDA out of memory` | Koşucu deneyi bir kez gradyan kontrol noktalamasıyla yeniden dener. Yine olmazsa Bölüm 5'te `GENEL_DEGISIKLIK = {"batch_size": 16, "grad_accum": 2}` |
| Model indirilemiyor | Hugging Face erişimi geçici olabilir; hücreyi yeniden çalıştırın. Tamamlanan deneyler korunur |
| "Paket özeti beklenenle eşleşmiyor" | Yerelde `python -m sentimenttr.research.colab_package` ve `python scripts/build_colab_notebook.py` çalıştırıp ikisini birlikte yükleyin |
| Oturum 12 saat dolmadan kapanıyor | Ücretsiz Colab süre garanti etmez. `BUTCE_DK` kullanın ve Drive'ı açın |
