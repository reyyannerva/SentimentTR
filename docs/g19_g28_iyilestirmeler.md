# G19–G28 İyileştirmeleri: yöntem, sonuçlar ve sınırlar

Bu belge G17 sonrası iyileştirme çalışmasının teknik kaydıdır. Ölçütler [g17_deney_protokolu.md](g17_deney_protokolu.md)
dosyasında önceden kaydedildi. **Yeni adaylar yalnızca train içi dev ayrımı ve validation üzerinde değerlendirildi.**
Test bölümü yalnızca önceden planlanmış K2 karşılaştırması için, raporlama amacıyla bir kez daha okundu
([k2_kelime_karakter.md](k2_kelime_karakter.md)).

## 1. İnsan inceleme aracı (G19, K1)

- Araç: `start_insan_inceleme.bat` → http://localhost:8502 (`src/sentimenttr/app/review_main.py`).
- Kuyruk: G11 hata analizindeki 60 kayıtlık inceleme formu, `review_id` ile eşlendi. Kayıtların 51'i tekil, 9'u birden
  fazla özdeş kayıtla eşleşti; ilk kayıt seçildi ve bu durum kuyrukta işaretlendi. Metinlerde kullanıcı adları
  maskelendi. Sıra 42 tohumuyla karıştırıldı. Kuyruk dosyası Git dışında tutulur: `artifacts/evaluation/g19/`.
- **Aşama 1 — kör etiketleme.** Yıldız, model tahmini, güven ve otomatik kategori gizlidir. Varsayılan seçim yoktur;
  karışık görüş işareti ve not alanı vardır. Her kayıt atomik olarak kaydedilir ve düzeltmeler sayılır.
- **Aşama 2 — karşılaştırma.** 60 kaydın tamamı etiketlenmeden açılmaz. İnsan–yıldız ve insan–model uyumu, Cohen
  kappa, kategori bazında sonuçlar ve (birden fazla etiketleyici varsa) etiketleyiciler arası uyum hesaplanır
  (`python -m sentimenttr.human_review --summary` → `reports/metrics/g19_insan_inceleme.json`).
- **Durum: ⛔ bekliyor.** İnsan etiketlemesi yapılmadı. Yapay zekâ etiketleri insan etiketi yerine konmadı;
  sonuç raporlanmadı.

## 2. Etiket kalitesi (G19)

Yöntem: yalnızca train bölümünde 5 katlı grup-ayrık çapraz doğrulama (kelime + karakter TF-IDF, dengeli LR; OOF
Macro-F1 0,621) ve Confident Learning (Northcutt vd., 2021). Etiketler değiştirilmedi, örnek silinmedi.

| Sınıf | Kayıt | Şüpheli payı | En sık önerilen sınıf |
|---|---|---|---|
| Olumsuz (1–2★) | 4.131 | %21,4 | Nötr (802) |
| Nötr (3★) | 3.610 | %24,5 | Olumsuz (478), Olumlu (407) |
| Olumlu (4–5★) | 66.668 | %10,0 | Nötr (6.054) |

- Yıldıza göre şüpheli payı: 1★ %15,3; 2★ %33,6; 3★ %24,5; 4★ %28,7; 5★ %7,2. Sınır yıldızlar (2★ ve 4★) en
  belirsiz olanlardır.
- Aynı metnin farklı yıldızlar aldığı çelişkili gruplarda şüpheli payı 2–3 kat daha yüksektir.
- 3★ yorumların 262'si yalnızca olumlu, 274'ü yalnızca olumsuz anahtar sözcük ipucu içerir. Bu ipuçları doğrulanmış
  etiket değildir.
- Hizmet (kargo/paket/satıcı) terimi geçen yorumlarda şüpheli payı daha düşüktür (%7,5'e karşı %11,8). Bu,
  "hizmet şikâyetleri yanlış etiketleniyor" hipotezini desteklemez.
- **Yakın tekrarlar:** Kesin metin grupları bölümler arasında ayrıktır. 1.056 normalleştirilmiş kısa kalıp
  (ortanca 14 karakter, ör. "çok güzel") bölümler arasında geçer ve test kayıtlarının %13,5'ini kapsar. Validation'da
  bu alt grubun Macro-F1 değeri 0,661, geri kalanınki 0,692'dir. Yakın tekrarlar başarıyı şişirmemektedir.
- **Sınır:** Bayraklar zayıf bir modelin görüşüdür ve model hatasını etiket hatasından ayıramaz. Gerçek gürültü oranı
  ancak rastgele örneklemli insan etiketlemesiyle ölçülebilir.

## 3. Model geliştirme (G20–G22)

- Yerel GPU yoktur. BERTurk koşuları CPU'da (fp32, 12 iş parçacığı) `python -m sentimenttr.finetune` ile yapılıyor;
  koşu başına yaklaşık 4,5–5 saat sürer. Kuyruk: G21-R43 (tohum 43) → G21-MT (3 sınıf + 5 yıldız çok görevli,
  λ = 0,5) → G21-R44 (tohum 44). Sonuçlar `python -m sentimenttr.model_development` ile
  `reports/metrics/g21_model_gelistirme.json` dosyasına yazılır.
- **İzleme metriği karşılaştırılabilir mi? (G20)** Evet. Defter 03 ve `finetune.py`'de eğitim izleme örneklemi
  (fit'ten rastgele 5.000 kayıt, tohum 42) ve dev aynı `predict_logits` işleviyle değerlendirilir. Bu işlev
  `model.eval()` çağırır, dolayısıyla dropout kapalıdır. Metrik işlevi ve sınıf eşlemesi de aynıdır. Sınıf bileşimi
  benzerdir: izleme Olumlu/Olumsuz/Nötr %89,9/%5,8/%4,3, dev %89,6/%5,6/%4,9. T02'deki 0,841 (izleme) ile 0,694 (dev)
  farkı bu nedenle ölçüm yapaylığı değil, eğitim örneklerinin ezberlenmesidir. Dev kaybı 2. epoktan sonra yükseldi.
- **Tohum kararlılığı (aynı tarif, validation):**

  | Koşu | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Dengeli doğruluk |
  |---|---|---|---|---|---|
  | T02 (tohum 42, GPU fp16) | 0,6922 | 0,7194 | 0,3905 | 0,9667 | 0,7065 |
  | G21-R43 (tohum 43, CPU) | 0,6918 | 0,7281 | 0,3831 | 0,9642 | 0,7189 |
  | G21-R44 (tohum 44, CPU) | 0,6838 | 0,7070 | 0,3835 | 0,9609 | 0,7130 |
  | Ortalama ± ss | 0,6893 ± 0,0047 | 0,7182 ± 0,0106 | 0,3857 ± 0,0042 | 0,9639 ± 0,0029 | 0,7128 ± 0,0062 |

  T02 tek tohum açısından şanslı bir koşu değildir; ortalamanın 0,003 üzerindedir. İzleme/dev Macro-F1 açığı her üç
  tohumda 0,14–0,15'tir (izleme 0,841 / 0,851 / 0,848; dev 0,694 / 0,699 / 0,697). R43 ve R44'te en iyi nokta ve
  en düşük dev kaybı 2. epokta görüldü, 3. epok iyileştirmedi. Ezberleme tohumdan bağımsızdır.
- **Adaylar (validation, T02'ye göre eşli grup bootstrap, 2.000 tekrar):**

  | Aday | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Δ Macro-F1 %95 GA | Terfi |
  |---|---|---|---|---|---|---|
  | G21-PH (T02 + dev'de seçilen sınıf ofseti) | 0,6938 | 0,7099 | 0,4051 | 0,9663 | [−0,0057; 0,0086] | Hayır |
  | G21-ENS (3 tohum olasılık ortalaması) | 0,6949 | 0,7240 | 0,3954 | 0,9653 | [−0,0037; 0,0092] | Hayır |
  | G21-MT (3 sınıf + 5 yıldız, tohum 42, CPU) | 0,6950 | 0,7199 | 0,4004 | 0,9647 | [−0,0064; 0,0112] | Hayır |

  Hiçbir aday terfi eşiğine (tohum ortalaması/üst sınırı + 0,01) ulaşmadı ve hiçbirinin GA'sı 0'ı dışlamadı. Olumlu
  F1 üç adayda da küçük ama GA'sı 0'ı dışlayan bir düşüş gösterdi (≈ −0,001 ile −0,002). PH'de Olumsuz F1 düştü
  (0,7194 → 0,7099) ve dengeli doğruluk kuralı karşılanmadı. **Karar: G092-T02 korunur** (protokol §5).
- Etiket yumuşatma (LS) ve logit ayarlı kayıp (LA) adayları kodda hazırdır, ancak CPU süresi nedeniyle çalıştırılmadı.
  GPU iş akışı için §8'e bakın.
- **Beş yıldız tahmini (G22, validation 15.949 kayıt; test kullanılmadı):** önceden kaydedilen gösterim ölçütü QWK ≥ 0,60
  ve 1★/5★ F1 ≥ 0,50'dir.

  | Model | QWK | Macro-F1 | Doğruluk | ±1 doğruluk | F1 1★ | F1 2★ | F1 3★ | F1 4★ | F1 5★ |
  |---|---|---|---|---|---|---|---|---|---|
  | Hep 5★ / eğitim önceliği | 0,000 | 0,176 | 0,783 | 0,896 | 0 | 0 | 0 | 0 | 0,878 |
  | TF-IDF + LR (dengeli, 5 sınıf) | 0,619 | 0,421 | 0,681 | 0,913 | 0,530 | 0,186 | 0,276 | 0,282 | 0,831 |
  | TF-IDF + Ridge regresyon (yuvarlanmış) | 0,650 | 0,362 | 0,716 | 0,951 | 0,223 | 0,206 | 0,251 | 0,268 | 0,864 |
  | **G21-MT yıldız başlığı** | **0,775** | **0,502** | 0,783 | 0,963 | **0,651** | 0,250 | 0,386 | 0,320 | 0,900 |

  G21-MT ölçütü geçer (grup bootstrap %95 GA, 1.000 tekrar: QWK [0,762; 0,787], 1★ F1 [0,618; 0,683], 5★ F1
  [0,896; 0,905]; ölçüt sınırları GA'nın altında kalır): en olası yıldız MAE 0,268, beklenen yıldız MAE 0,409, en olası yıldız ECE 0,071 (kalibre
  edilmedi). Yıldız başlığının duygu grubu ile aynı modelin 3 sınıf başlığı kayıtların %97,9'unda uyuşur. 2★ ve 4★
  tahminleri zayıftır. Karışıklık matrisinde 4★'lerin %51'i 5★ olarak tahmin edilir. Bu nedenle özellik **deneysel**
  olarak, "Akıllı yorum analizi" sayfasında varsayılan olarak kapalı bir seçenekle sunulur. Model hash'i doğrulanır,
  uyuşmazlık gösterilir; kanıt `src/sentimenttr/resources/star_model_G21-MT.json`.

## 4. Kalibrasyon ve belirsizlik (G23)

- **Kök neden:** G09.2'deki izotonik regresyon, en yüksek softmax olasılığını "tahmin doğru mu" değişkenine
  eşliyordu. Dev ayrımında düşük olasılık bölgesi seyrek ve çoğunlukla hatalı olduğundan ilk basamak 0'a oturdu.
  Validation tahminlerinin %0,17'si tam 0 güvenilirlik aldı.
- **Seçim:** fit dev'de, seçim validation'da yapıldı ve sınıf kararını değiştirmeme koşulu belgelenmiş ek kural olarak
  eklendi.

| Yöntem | ECE | Brier | NLL | Karar değişimi |
|---|---|---|---|---|
| Kalibrasyonsuz | 0,0258 | 0,1210 | 0,2369 | — |
| **Sıcaklık (T = 1,149)** | **0,0181** | **0,1188** | **0,2313** | **%0** |
| Vektör ölçekleme | 0,0105 | 0,1030 | 0,2030 | %3,27 (Macro-F1 0,656'ya düşer) — reddedildi |

- Önceden kayıtlı "ECE ≤ izotonik + 0,005" koşulu **karşılanmadı**: izotonik ECE 0,0071'dir, ancak olasılık değil
  doğruluk eşlemesidir. Bu durum raporda açıkça belirtildi.
- Güven düzeyleri (eşikler 0,95 / 0,86): Yüksek %98,6 doğru (tahminlerin %70,9'u), Orta %91,6 (%14,6), Düşük %61,6
  (%14,6). Bu değerler validation'a aittir.
- **Sınır:** 0,6–0,8 güven aralığında model 10–15 puan aşırı güvenlidir.

## 5. Girdi kalitesi (G23)

- Train bölümünden sözlük çıkarıldı: 17.517 sözcük, en az 3 belgede geçenler. Dosya Git dışındadır; yoksa kapı
  "bilinmeyen sözcük" denetimini atlar.
- Validation (15.949 yorum): uygun 15.918, uyarılı 28, desteklenmeyen 1, geçersiz 2 (yalnızca nokta).
  Reddedilme oranı %0,019.
- **Kabul edilen sondalar:** "İyi", "Kötü", "Süper", "Eh", "cok guzel urun", "mükemmmeeele".
- **Desteklenmeyen sondalar:** "asdfgh qwerty", "Das Produkt ist schlecht."
- **Geçersiz:** yalnızca rakam ve noktalama.
- **Uyarılı:** "👎". İngilizce bir yorum ise kabul edildi, yani kapı dil tespiti yapmaz.
- Emoji kanıtı: dev + validation'daki 35 yalnızca-emoji yorumun 34'ü olumludur. Bu yüzden yalnızca-emoji girdilerde
  güven en fazla "Düşük" gösterilir.

## 6. Sağlamlık ve açıklanabilirlik (G24)

Ayrıntı: [g24_saglamlik.md](g24_saglamlik.md). Önceden kayıtlı 7 ölçütten 6'sı karşılandı. G16 setinin regresyon
ölçütü, girdi kapısının bilinçli reddettiği 3 anlamsız madde nedeniyle formel olarak karşılanmadı. Kelime silme
açıklamasında en etkili iki kelimenin silinmesi, rastgele iki kelimenin silinmesinden ortalama 5 kat daha büyük
olasılık düşüşü yarattı. Bu bir tutarlılık sınamasıdır, nedensellik kanıtı değildir.

## 7. Müşteri deneyimi analitiği ve uygulama (G25–G26)

- "Memnun müşteri payı" ifadesi "4–5 yıldızlı yorumların oranı" olarak değiştirildi. Tüm oranların yorum düzeyinde
  olduğu (müşteri düzeyinde olmadığı) arayüzde belirtilir. Veri setinde müşteri kimliği, tarih veya kategori yoktur;
  bunlar uydurulmadı.
- Ürün karşılaştırmasında 1–2★ oranları için Wilson %95 güven aralıkları gösterilir.
- **Konu keşfi:** 8 konuluk sabit anahtar kelime sözlüğü kullanılır; her konunun 1–2★ ve 4–5★ yorumlardaki geçme oranı
  gösterilir. Arayüzde "doğrulanmamış anahtar kelime sezgisi" olarak etiketlenir. Denetimli bir ABSA modeli değildir;
  olumsuzluk ve bağlamı dikkate almaz.
- **Yorum analizi:** isteğe bağlı gerçek yıldız girişi ve puan–metin çelişkisi uyarısı; normalize entropi.
- **Toplu analiz:** girdi durumu, dosya içi yineleme, isteğe bağlı yıldız sütunuyla "Uyumlu / Uyumsuz / Ters yön",
  filtreler ve metin araması.
- Hafif yedek model etkinken Genel Bakış BERTurk metriklerini göstermez.
- Mobil görünümde kenar çubuğu kapalı başlar (`initial_sidebar_state="auto"`).

## 8. Artefakt güveni, temiz kurulum ve defterler (G27)

- **Model kaydı:** dondurulmuş kayıt depodadır. Yerel kayıt (`artifacts/models/local_registry.json`) açık `--trust`
  onayı ister ve yalnızca safetensors kabul eder. 3 sınıf, bölme parmak izi ve "teste erişilmedi" koşulları denetlenir;
  her yüklemede SHA-256 doğrulanır. Doğrulama hiçbir koşulda kapatılmaz. Kayıt örneği:

  ```powershell
  .\.venv\Scripts\python.exe -m sentimenttr.model_registry register artifacts\models\g21\G21-R43 --model-id YEREL-R43 --trust
  $env:SENTIMENTTR_MODEL = "YEREL-R43"; .\start_sentimenttr.bat
  ```

- **GPU iş akışı (LS/LA ve ek tohumlar):** `sentimenttr.finetune` cihazdan bağımsızdır. Colab'da depo ve
  `data/export/sentimenttr_colab_v1.zip` yüklendikten sonra şu komutla çalışır:

  ```bash
  python -m sentimenttr.finetune --run-id G21-LS --loss label_smoothing
  ```

  Veri paketinde test satırı yoktur; modül SHA-256 değerini ve bölme parmak izini doğrular. Çıktı paketi yerelde
  yukarıdaki kayıt komutuyla içe alınır.
- **Temiz kurulum:** `.tmp/temiz_ortam` üzerinde README adımları uygulandı. `pip check` temiz çıktı. Kalibrasyon
  kaynağı düzenlenemez kurulumda da pakete dahil. 206 testin 204'ü geçti; başarısız 2 test geliştirme ortamının
  kimliğini (proje `.venv`'i ve `sentimenttr` çekirdeği) denetler ve ayrı ortamda tasarım gereği başarısız olur.
  Kayıt: `reports/metrics/g27_temiz_kurulum.json`. Sıfırdan veri/model yeniden üretimi bu kapsamda yapılmadı.
- **Defterler:** 01, 02 ve 04 proje çekirdeğiyle hatasız çalıştırıldı (`scripts/run_notebooks.py`). 03 Colab GPU
  eğitim defteridir ve yerelde çalıştırılmadı. Depodaki defterler çıktısız tutulur.

## 9. Doğrulama (G28)

- Birim ve uygulama testleri: `pytest` (G23/G27 için 38 yeni test).
- **Görünüm denetimi:** 1440 / 1024 / 768 / 390 px genişliklerinde 6 sayfanın hiçbirinde sayfa düzeyinde yatay taşma
  veya hata kutusu yok. Mobilde kenar çubuğu kapalı başlıyor. Model laboratuvarında sekme çubuğu ve tablolar kendi
  içinde yatay kaydırılır. Kayıt: `reports/metrics/g28_gorunum_denetimi.json`.
- **Performans (eşzamanlı eğitim yükü yok):** `scripts/measure_performance.py` → `reports/metrics/g28_performans.json`.
  Model yükleme 3,96 sn, süreç belleği yükleme sonrası 410 MB. Tek yorum ortancası 21,0 ms, p95 26,9 ms (n = 144).
  Toplu işlem 45,8 yorum/sn; açıklama (kelime çıkarma) ortancası 120 ms. Deneysel yıldız modeli ek ≈ 377 MB bellek
  kullanır ve tek yorum ortancası 25,2 ms'dir. İki model birlikte yüklüyken süreç ≈ 1,2 GB'tır ve 1,5 GB bütçe
  içindedir. Eğitim yükü altında önceki ölçüm 111 ms ortanca idi.
