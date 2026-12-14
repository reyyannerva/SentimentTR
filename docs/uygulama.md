# SentimentTR Uygulaması — Teknik Belge

Bu belge, `src/sentimenttr/app/` altındaki Streamlit uygulamasının yapısını, güvenlik önlemlerini, ölçülmüş
başarımını ve doğrulama yöntemini açıklar. Uygulama **yerel çalışan, üretim kalitesinde bir prototiptir**; harici
dağıtım, yük testi veya güvenlik sertifikasyonu yapılmamıştır.

## Başlatma

| Yöntem | Komut |
|---|---|
| Önerilen | `start_sentimenttr.bat` (proje kökünde çift tıklama) |
| Elle | `.venv\Scripts\python.exe -m streamlit run src\sentimenttr\app\main.py` |
| Adres | http://localhost:8501 (yalnızca `localhost`; `.streamlit/config.toml`) |

Başlatıcı şunları yapar: sanal ortamı ve paketleri denetler; nihai model (`artifacts/models/g092/T02/model/model.safetensors`)
ve veritabanı (`data/database/reviews.db`) için Türkçe durum mesajı yazar; `TEMP`, `TMP`, `HF_HOME`, `TORCH_HOME`
değişkenlerini proje dizinine yönlendirir; `HF_HUB_OFFLINE=1` ve `TRANSFORMERS_OFFLINE=1` ile ağ erişimini kapatır;
8501 portu doluysa ikinci sunucu başlatmaz. `SENTIMENTTR_NO_BROWSER=1` tarayıcı açılmasını engeller (otomatik testler için).

## Katmanlar

| Modül | Sorumluluk |
|---|---|
| `main.py` | Sayfa yapılandırması, tema, gezinme (`st.navigation`), kenar çubuğu durum göstergesi |
| `services.py` | Model yükleme ve özet doğrulaması, çıkarım, açıklama, CSV okuma/dışa aktarma, salt okunur SQL, günlük |
| `state.py` | `st.cache_resource` (model, veritabanı bağlantısı) ve `st.cache_data` (sorgular, raporlar) sarmalayıcıları |
| `ui.py` | Tasarım sistemi: CSS değişkenleri, KPI kartları, notlar, boş durumlar, rozetler, Türkçe sayı biçimleri |
| `charts.py` | Altair grafikleri (Türkçe yerel ayar, ortak eksen/renk kuralları) |
| `views/*.py` | Altı sayfa: genel bakış, yorum analizi, toplu analiz, ürün analitiği, model laboratuvarı, sistem |

Ön işleme ve etiket eşlemesi değerlendirme hattıyla ortaktır (`sentimenttr.preprocessing`,
`sentimenttr.evaluation.CLASS_ORDER`). Model, Streamlit yeniden çalıştırmalarında ve sayfa geçişlerinde yeniden
yüklenmez (`st.cache_resource`).

## Model yükleme ve yedek davranış

Model, güven sırasına göre yüklenir (`services.load_active_model`, `sentimenttr.model_registry`):

1. **İsteğe bağlı yerel kayıtlı model.** `SENTIMENTTR_MODEL` ortam değişkeni bir yerel kayıt kimliği veriyorsa ve
   `artifacts/models/local_registry.json` içindeki tüm SHA-256 özetleri doğrulanırsa bu model kullanılır. Kayıt
   yalnızca açık onayla yapılır (`python -m sentimenttr.model_registry register <paket> --model-id <kimlik> --trust`).
   Paket yalnızca safetensors ağırlıkları içermeli, 3 sınıflı olmalı, dondurulmuş bölme parmak izini taşımalı ve
   test bölümüne erişmemiş olmalıdır. Model dizininde pickle tabanlı dosya varsa kayıt reddedilir. Yerel modelin test
   metriği yoktur; arayüz yalnızca validation metriklerini gösterir.
2. **Dondurulmuş nihai model G092-T02.** `final_model_registry.json` içindeki 9 dosyanın SHA-256 özetleri doğrulanır.
   Kalibrasyon dosyası (`src/sentimenttr/resources/calibration_G092-T02.json`) yalnızca içindeki `model_sha256`
   değeri modelin özetiyle eşleşirse kullanılır; eşleşmezse olasılıklar kalibre edilmemiş olarak etiketlenir.
3. **Hafif yedek model G091-010.** Joblib dosyası yalnızca kayıttaki SHA-256 özeti doğrulanırsa açılır. Bu model
   etkinken arayüz BERTurk metriklerini göstermez; Genel Bakış sayfası G091-010'un kendi metriklerini gösterir.
4. Hiçbir model yoksa tahmin sayfaları açık bir hata mesajıyla devre dışı kalır; diğer sayfalar çalışır.

Bütünlük doğrulaması hiçbir koşulda kapatılmaz. Kullanıcının yüklediği dosyalar hiçbir zaman pickle olarak çözülmez.

## Güvenilirlik terminolojisi (G23)

- **Kalibre edilmiş sınıf olasılığı:** BERTurk logitleri sıcaklık ölçeklemesiyle (T = 1,149) kalibre edilir. Sınıf
  kararı değişmez. Kalibrasyon eğitim içi dev ayrımında fit edildi, validation'da önceden kayıtlı kuralla seçildi;
  test kümesinde değerlendirilmedi.
- **Kalibre edilmiş güven:** en olası sınıfın kalibre olasılığı. Eski izotonik "tahmini güvenilirlik", seyrek bölgede
  0 değerine düşebildiği için (G16 bulgusu) kaldırıldı.
- **Güven düzeyi:** Yüksek ≥ 0,95, Orta ≥ 0,86, Düşük < 0,86. Eşikler dev ayrımında yerel doğruluk hedeflerine göre
  seçildi. Validation doğruluğu: Yüksek %98,6 (tahminlerin %70,9'u), Orta %91,6 (%14,6), Düşük %61,6 (%14,6).
- **Belirsizlik:** normalize entropi (0 = kesin, 1 = sınıflar eşit).
- **Bilinen sınır:** 0,6–0,8 güven aralığında model validation'da hâlâ 10–15 puan aşırı güvenlidir. Hafif modelde
  güven, karar marjından izotonik eşlemeyle tahmin edilir ve "tahmini güvenilirlik" olarak adlandırılır.

## Girdi doğrulama ve gizlilik

- Ortak girdi kapısı (`sentimenttr.input_quality.assess`, tüm modeller için tek nokta):
  - **Geçersiz:** boş, 5.000 karakterden uzun veya harf/emoji içermeyen metin.
  - **Desteklenmeyen:** hiçbir sözcüğü yalnızca train bölümünden çıkarılmış sözlükte bulunmayan metin. Eşleme tam,
    Türkçe karakter katlamalı, harf tekrarı sadeleştirilmiş, ≥ 4 harfli kök ve yakın yazım ile yapılır.
  - **Uyarılı:** yalnızca emoji ya da bilinen sözcük oranı %50'nin altında. Bu durumda güven düzeyi en fazla "Düşük"
    gösterilir.

  Geçersiz ve desteklenmeyen girdiler modele gönderilmez. Validation kümesinde reddedilme oranı %0,019'dur (3 kayıt).
  Bu kapı sezgiseldir; genel dağılım dışı (OOD) tespiti değildir. İngilizce metinler örneğin kabul edilebilir.
- Tekil yorum: en fazla 5.000 karakter; boş/yalnızca boşluk girişi reddedilir; isteğe bağlı gerçek yıldız girilirse
  tahminle karşılaştırılır (yıldız modele girdi olarak verilmez); çok kısa (≤ 2 kelime) ve zıtlık bağlacı
  içeren yorumlar için uyarı gösterilir (model çıktısı değiştirilmez).
- Deneysel yıldız tahmini (isteğe bağlı onay kutusu): ayrı G21-MT modeli ilk kullanımda yüklenir (≈ 0,38 GB ek bellek,
  tek yorum ortancası ≈ 25 ms). Ağırlıklar yalnızca safetensors biçiminden ve
  `src/sentimenttr/resources/star_model_G21-MT.json` içinde sabitlenen SHA-256 eşleşirse yüklenir; dosya yoksa seçenek
  görünmez. En olası yıldız, beklenen yıldız (olasılık ağırlıklı ortalama), verilen puan ve 3 sınıf tahmini ayrı
  gösterilir; yıldız grubu ile 3 sınıf tahmini ayrışırsa uyarı verilir. Yıldız, 3 sınıf tahmininden türetilmez.
- CSV: en fazla 5 MB ve 2.000 satır; UTF-8, UTF-8 BOM, Windows-1254; ayırıcı yalnızca `, ; sekme |` arasından
  algılanır (boşluk ayırıcı sayılmaz). Boş yorumlar atlanmaz, "Geçersiz" olarak işaretlenir ve sayılır. Her satıra
  girdi durumu ve dosya içi yineleme işareti eklenir. İsteğe bağlı yıldız sütunu seçilirse puan–metin uyumu
  ("Uyumlu", "Uyumsuz", "Ters yön") hesaplanır. Sonuçlar tahmine, güven düzeyine, girdi durumuna, yinelemeye ve
  uyumsuzluğa göre filtrelenebilir ve metin içinde aranabilir.
- Dışa aktarma: `=`, `+`, `-`, `@`, sekme veya satır başıyla başlayan metin hücrelerine `'` eklenir (formül
  enjeksiyonu koruması); UTF-8 BOM ile Excel uyumludur.
- Yüklenen dosyalar diske yazılmaz; "Yeni analiz" düğmesi dosyayı ve sonuçları oturumdan temizler.
- Günlük (`.tmp/logs/sentimenttr_app.log`) yalnızca olay adı, model kimliği, sayı ve süre içerir; 64 karakterden uzun
  metin alanları yazılmaz.
- SQLite bağlantısı `mode=ro` ile açılır; tüm ürün sorguları parametrelidir.

## Ölçülmüş başarım (bu dizüstü bilgisayar, CPU, 12.12.2026)

| Ölçüm | Değer |
|---|---|
| Sunucu soğuk başlatma (başlatıcıdan sağlık yanıtına) | 3,1 sn |
| Nihai model yükleme (ilk tahmin sayfasında, bir kez) | 3,8–5,8 sn |
| Model belleği | ≈ 260–270 MB (süreç toplamı ≈ 0,8–0,9 GB) |
| Tekil yorum, ısınmış model (ortanca, 15 ölçüm) | 25,8 ms (22–33 ms) |
| 30 demo yorumun toplu analizi | 0,47–0,66 sn |
| Validation tamamı (15.949 yorum, kayıttan) | 323 sn (49,4 yorum/sn) |
| Veri seti özeti sorgusu (ilk çağrı, sonra önbellekte) | ≈ 0,44 sn |
| Ürün tablosu sorgusu | ≈ 0,10 sn |
| Ürün puan dağılımı / görülmemiş yorum örneklemi | < 5 ms |

Tek yorum açıklaması (kelime çıkarma duyarlılığı) her kelime için ek bir ileri geçiş gerektirir; en fazla 60 kelime
değerlendirilir.

## Doğrulama

- `tests/test_app.py`: her sayfanın hatasız çizimi, giriş noktası, tekil ve toplu akış, CSV kodlama/ayırıcı/sınır
  durumları, dışa aktarma güvenliği, uyarı kuralları, parametreli ve salt okunur SQL, günlük gizliliği.
- `scripts/capture_screenshots.py`: çalışan uygulamada başsız Edge ile uçtan uca akış (olumlu/olumsuz/karışık analiz,
  CSV yükleme, toplu analiz, filtre, indirme, ürün uyumu, laboratuvar sekmeleri, sistem sayfası, 1024 px görünüm);
  her sayfada Streamlit hata kutusu sayısını ve yatay taşmayı denetler, ekran görüntülerini
  `reports/figures/uygulama/` altına kaydeder.

## Bilinen sınırlamalar

- Dosya yükleyicinin "Drag and drop file here / Browse files / Limit 5MB per file" metinleri Streamlit tarafından
  sabittir ve Türkçeleştirilemez.
- `st.dataframe` yüzde sütunları tarayıcının yerel ayarına göre biçimlenir.
- Karışık görüşlü yorumlar tek bir genel etiketle sınıflandırılır; görünüm tabanlı analiz yoktur.
