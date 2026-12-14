# SentimentTR

**Türkçe ürün yorumlarında memnuniyet analizi.** SentimentTR, Trendyol ürün yorumlarını **Olumsuz**, **Nötr** ve
**Olumlu** olarak sınıflandırır. Proje dört bileşenden oluşur:

- Bronze–Silver–Gold katmanlı bir SQLite veri hattı.
- Klasik makine öğrenmesi ve BERTurk modelleri.
- Kayıt altına alınmış bilimsel deneyler.
- Yerelde ve çevrimdışı çalışan bir Streamlit uygulaması.

![SentimentTR — Akıllı Yorum Analizi](reports/figures/uygulama_final/masaustu/102_yorum_analizi_karisik.png)

## Temel sonuçlar

Nihai model **T02**: sınıf ağırlıklı BERTurk ince ayarı. Sonuçlar, model seçimi dondurulduktan sonra bir kez
değerlendirilen **bağımsız test kümesine** (15.946 yorum) aittir.

| Model | Macro-F1 [%95 GA] | Accuracy | F1 Olumsuz | F1 Nötr | F1 Olumlu |
|---|---:|---:|---:|---:|---:|
| Çoğunluk sınıfı tabanı | 0,315 | 0,896 | 0,000 | 0,000 | 0,945 |
| En iyi klasik model (kelime+karakter TF-IDF) | 0,652 [0,633; 0,671] | 0,909 | 0,653 | 0,344 | 0,959 |
| **BERTurk T02** | **0,677 [0,659; 0,695]** | **0,918** | **0,704** | **0,362** | **0,966** |

- **Nötr sınıfı zayıftır:** testte F1 0,362. Hataların büyük kısmı Nötr sınırındadır.
- **Accuracy yanıltıcıdır:** yorumların %89,6'sı olumlu olduğu için, her yoruma "Olumlu" diyen taban bile 0,896
  accuracy alır. Bu yüzden birincil ölçüt Macro-F1'dir.

## Hızlı başlangıç

```powershell
git clone https://github.com/reyyannerva/SentimentTR.git
cd SentimentTR
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pip install -e .
start_sentimenttr.bat        # http://localhost:8501
```

Model ağırlıkları ve veri bu depoda yoktur. Uygulama dosyalar olmadan da açılır, ancak bu durumda yalnız kayıtlı
sonuçları gösterir:

- **Tahmin için:** T02 model paketini yerleştirin ([model dosyaları](docs/model_dosyalari.md)).
- **Ürün analitiği için:** veri setini hazırlayın (aşağıda §8).

## İçindekiler

1. [Problem ve katkılar](#1-problem-ve-katkılar)
2. [Veri kümesi](#2-veri-kümesi)
3. [Veri mimarisi](#3-bronzesilvergold-veri-mimarisi)
4. [Modelleme akışı ve yöntemler](#4-modelleme-akışı-ve-yöntemler)
5. [Deneyler ve bulgular](#5-deneyler-ve-bulgular)
6. [Uygulama](#6-uygulama)
7. [Kurulum](#7-kurulum)
8. [Veri ve model dosyalarının edinilmesi](#8-veri-ve-model-dosyalarının-edinilmesi)
9. [SQL ve defterler](#9-sql-ve-defterler)
10. [Testler](#10-testler)
11. [Klasör yapısı](#11-klasör-yapısı)
12. [Sınırlılıklar, etik ve gizlilik](#12-sınırlılıklar-etik-ve-gizlilik)
13. [Belgeler](#13-belgeler)

## 1. Problem ve katkılar

Ürün yorumları kalite, beden, kargo ve satış sonrası hizmet hakkında doğrudan geri bildirim taşır, ancak hacim
büyüdükçe elle okunamaz. Otomatik sınıflandırmayı zorlaştıran etkenler şunlardır:

- Türkçenin eklemeli yapısı ve olumsuzluk ekleri.
- Gündelik yazımda Türkçe karakterlerin atlanması.
- Güçlü sınıf dengesizliği.

| Yıldız | Sınıf |
|---|---|
| 1–2 | Olumsuz |
| 3 | Nötr |
| 4–5 | Olumlu |

> Etiketler yıldız puanından türetilmiş **vekil etiketlerdir**; insan tarafından yapılmış duygu etiketlemesi
> değildir. Model, yorum metninden yıldız sınıfını tahmin eder.

**Teknik katkılar:**

- **Grup tabanlı veri bölme ve veri sızıntısı denetimleri:**
  - Aynı temizlenmiş metin yalnız tek bir bölümde yer alır (StratifiedGroupKFold).
  - Bölmenin SHA-256 parmak izi alınır.
  - Model seçimi yalnız validation ile yapılır.
  - 12 sızıntı denetimi uygulanır.
  - Yakın tekrarlar ve ürün örtüşmesi için §12'ye bakın.
- **Yeniden üretilebilir veri hattı:** ham veri SHA-256 ile doğrulanır. ETL idempotenttir. ETL ve bölme sıfırdan
  yeniden üretildiğinde aynı sayımlar ve aynı bölme manifesti elde edilir.
- **Kayıt altına alınmış araştırma:** 13 yöntem ailesinde 224 deney kaydı tutulur. Seçim, Holm düzeltmeli grup
  bootstrap ile ve önceden belirlenen terfi ölçütleriyle yapılır. Başarısız yöntemler de raporlanır.
- **Etiket tutarlılığı araştırması:** Confident Learning ile şüpheli etiket analizi ve 60 kayıtlık sınırlı bir insan
  doğrulaması yapılmıştır.
- **Güvenilir ürün katmanı:**
  - Model dosyaları SHA-256 özetiyle doğrulanır.
  - Sıcaklık ölçeklemesiyle kalibre edilmiş güven gösterilir.
  - Kelime düzeyinde açıklama verilir.
  - Girdi denetimi yapılır.
  - Yedek model kullanılıyorsa bu açıkça belirtilir.

## 2. Veri kümesi

| Özellik | Değer |
|---|---|
| Kaynak | [Trendyol Product Reviews and Ratings Dataset](https://www.kaggle.com/datasets/alpsencerzdemir/trendyol-product-reviews-and-ratings-dataset) (Kaggle, sürüm 1) |
| Lisans | Kaggle'da **MIT** olarak etiketlenmiştir. Kaggle genel API'sinden 14.12.2026'da doğrulandı ([kayıt](reports/final_evidence/veri/kaggle_lisans_dogrulamasi.json)). Etiket, yükleyenin beyanıdır; yorumlar Trendyol.com'dan kazınmıştır |
| Ham kayıt / ürün | 110.180 yorum / 735 ürün; sütunlar: ürün adı, 1–5 yıldız, yorum metni |
| Temizlenmiş (Silver) | 106.304 yorum (3.876 tam tekrar çıkarıldı) |
| Sınıf dağılımı (Silver) | Olumsuz %5,6 · Nötr %4,9 · Olumlu %89,6 |
| Bölme (tohum 42) | eğitim 74.409 · validation 15.949 · test 15.946 |

Ham veri ve veritabanı bu depoda **paylaşılmaz**. Ayrıntılar:
- [veri kaynağı ve doğrulama](docs/veri_kaynagi_ve_dogrulama.md)
- [veri sözlüğü](docs/veri_sozlugu.md)
- [lisans ve etik](reports/final_evidence/veri/g40_veri_kaynagi_lisans_etik.md)

## 3. Bronze–Silver–Gold veri mimarisi

![Bronze–Silver–Gold](reports/final_evidence/etl/diyagramlar/02_bronze_silver_gold.png)

| Katman | İçerik |
|---|---|
| Bronze | Değiştirilmemiş ham kopya (`bronze_reviews`) ve ETL meta verisi |
| Silver | Türkçe ön işleme, kişisel bilgi maskeleme (e-posta, URL, telefon), tam tekrarların çıkarılması, çelişki bayrakları |
| Gold | Model girdisi (`gold_model_ready`, `gold_text_model_input`) ve analiz görünümleri |

Şema: [`sql/schema.sql`](sql/schema.sql) · Ayrıntı: [veri mimarisi](docs/veri_mimarisi.md).

## 4. Modelleme akışı ve yöntemler

![Ham veriden çıkarıma](reports/final_evidence/etl/diyagramlar/04_hamdan_cikarima_akis.png)

| Grup | Yöntemler |
|---|---|
| Taban | Çoğunluk sınıfı, rastgele, sözlük tabanlı |
| Klasik | Kelime ve karakter TF-IDF; Lojistik Regresyon, Multinomial NB, LinearSVC; sınıf ağırlıklandırma; kelime+karakter topluluğu |
| Transformer | `dbmdz/bert-base-turkish-cased` (BERTurk) ince ayarı. T02 ayarları: `max_length` 72, lr 2e-5, batch 32, 3 epoch, √ ters frekans sınıf ağırlıklı çapraz entropi, sıcaklık ölçekleme (T = 1,149). Colab T4 üzerinde 589 s |
| Araştırma | XLM-R large, Qwen3-0.6B + LoRA, görev uyarlamalı ön eğitim (TAPT), sıralı ve çok görevli başlıklar, gürültüye dayanıklı kayıplar, karşıtsal öğrenme, Confident Learning, bilgi damıtma, yığınlama |

## 5. Deneyler ve bulgular

### Ölçüm kümeleri

Sonuçlar üç ayrı kümede ölçülmüştür ve bu kümeler birbiriyle karıştırılmamalıdır:

| Küme | Kullanım |
|---|---|
| **Validation (ham)** | Modeller doğrudan validation'da ölçülür. Model seçimi burada yapılır. Çok sayıda denemede kullanıldığı için iyimser olabilir |
| **Validation (dev ofsetli)** | Karar ofseti, eğitimden ayrılmış dev kümesinde öğrenilir ve validation'a uygulanır. Ham validation değerleriyle doğrudan karşılaştırılamaz |
| **Bağımsız test** | Yalnız dondurulmuş nihai modeller için ve bir kez kullanılır |

T02'nin değerleri: validation (ham) 0,692, validation (dev ofsetli) 0,694, bağımsız test **0,677**. Eğitim
örneklemi ile validation arasındaki fark 0,149'dur.

### 13 yöntem ailesi, 224 deney kaydı

224 kaydın tamamı bağımsız ve tam bir model eğitimi değildir:

- 54'ü pilot veya küçük ölçekli denemedir.
- Bir kısmı, kayıtlı model çıktıları üzerinde birleştirme ya da kalibrasyon denemesidir.
- Bir deney grubunun Colab sonuç arşivi kaybolmuştur. Bu grubun metrikleri kurtarılmış bir özetten alınmıştır ve
  yeniden üretilemez.

| Yöntem ailesi | Kayıt | En iyi Macro-F1 | Ölçüm kümesi |
|---|---:|---:|---|
| Klasik ML | 86 | 0,657 | validation (ham) |
| Topluluk, füzyon ve yığınlama | 24 | 0,700 | validation (bir kez; üst model dev'de) |
| Transformer ince ayarı (BERTurk) | 18 | 0,692 | validation (ham) |
| Türkçe ön işleme görünümleri | 15 | 0,678 | validation (dev ofsetli) |
| Farklı kodlayıcılar ve transfer öğrenme | 13 | 0,689 | validation (dev ofsetli) |
| Sıralı ve çok görevli öğrenme | 12 | 0,695 | validation (ham) |
| Etiket gürültüsü ve kalitesi | 11 | 0,683 | validation (dev ofsetli) |
| Gelişmiş kayıp fonksiyonları | 11 | 0,681 | validation (dev ofsetli) |
| Sınıf dengeleme | 10 | 0,685 | validation (dev ofsetli) |
| Donmuş temsil üzerinde yeniden öğrenme | 9 | 0,694 | validation (dev ofsetli) |
| Bilgi damıtma | 8 | 0,693 | validation (bir kez; üst model dev'de) |
| Karşıtsal öğrenme | 4 | 0,683 | validation (dev ofsetli) |
| Cümle / karşıtlık parçası düzeyi | 3 | 0,699 | validation (bir kez; üst model dev'de) |

En yüksek validation değeri bir yığınlama modeline aittir: 0,7004. Bu değerin T02'ye farkı +0,0067'dir (%95 GA
[−0,003; 0,016], Holm p = 0,85), yani istatistiksel olarak anlamlı değildir. Üstelik çıkarım maliyeti 16,6 kat
fazladır. Bu nedenle nihai model **T02** olarak kalmıştır. Hiçbir aday, önceden belirlenen terfi ölçütlerini
karşılamamıştır.

Envanter: [tum_deneyler_envanteri.csv](reports/final_evidence/tum_deneyler_envanteri.csv) ·
[deney kronolojisi](reports/final_evidence/deney_kronolojisi.md).

![Yöntem ailelerinin kazancı](reports/figures/final_g78/yontem_kazanclari.png)

### Ablasyon (validation Macro-F1)

| Etken | Önce → sonra | Fark |
|---|---|---:|
| BERTurk'te sınıf ağırlıklı kayıp | 0,651 → 0,692 | +0,041 |
| En iyi klasik model → BERTurk T02 | 0,657 → 0,692 | +0,035 |
| Kelime TF-IDF'e karakter n-gram eklemek (LR) | 0,601 → 0,620 | +0,020 |
| Kelime yerine karakter TF-IDF (LR) | 0,601 → 0,590 | −0,010 |
| T02 ve klasik model füzyonu | 0,692 → 0,693 | +0,000 |

Kelime ve karakter TF-IDF karşılaştırması ayrıca test kümesinde de yapılmıştır. Bu, önceden planlanmış ve onaylanmış
tek ek test okumasıdır ve T02 seçimini etkilememiştir ([belge](docs/k2_kelime_karakter.md)).

### Hata analizi ve etiket tutarlılığı

![Test karışıklık matrisi](reports/figures/g10/test_karisiklik_matrisi.png)

- Test hatalarının %84,6'sı Nötr sınıfının karıştığı hatalardır. 3★ yorumlarda doğruluk yaklaşık 0,40'tır.
- Confident Learning, Nötr ve 2★ kayıtlarının önemli bir kısmını şüpheli etiket olarak işaretledi.
- 60 kayıtlık insan doğrulamasında yıldız etiketi ile insan etiketi %73,3 uyuştu (Cohen κ 0,58). 3★ kayıtlarında uyum
  %25'tir. Bu doğrulamanın sınırları:
  - tek değerlendirici vardır;
  - bazı kayıtlarda yapay zekâ danışmanlığı alınmıştır;
  - kayıtlar yıldıza göre tabakalı seçilmiştir;
  - kayıtlar T02 için örneklem içidir.

  Bu nedenle bağımsız bir test sayılmaz.
- Bulgular, Nötr hatalarının bir kısmının yıldızdan türetilen etiket tanımından kaynaklandığı **hipoteziyle**
  uyumludur. Bu bir nedensellik kanıtı değildir.

Ayrıntılar:
- [bağımsız test](docs/final_test.md)
- [hata analizi](docs/hata_analizi.md)
- [model seçimi](docs/model_secimi.md)
- [bilimsel bulgular ve sınırlamalar](reports/final_evidence/bilimsel_bulgular_ve_sinirlamalar.md)
- [başarısız yöntemler](reports/final_evidence/basarisiz_yontemler_ve_nedenleri.md)
- [insan doğrulaması](docs/g81_etiketleme_analizi_ve_nihai_kapanis.md)

## 6. Uygulama

| Sayfa | İçerik |
|---|---|
| Genel Bakış | Veri, model ve sonuç özeti |
| Akıllı Yorum Analizi | Tekil tahmin, kalibre güven, belirsizlik, kelime etkisi vurgusu, puan–metin çelişkisi, deneysel 1–5 yıldız tahmini |
| Toplu Yorum Analizi | CSV yükleme (5 MB / 2.000 satır), filtreleme, güvenli CSV dışa aktarımı; dosyalar diske yazılmaz |
| Ürün Analitiği | Ürün dağılımları, Wilson güven aralıklı karşılaştırma, salt okunur parametreli SQL |
| Model Laboratuvarı | Yöntem aileleri, nihai seçim, bağımsız test, araştırma haritası, insan doğrulaması |
| Sistem ve Güvenilirlik | Mimari, sızıntı denetimleri, kalibrasyon, gizlilik, çalışma zamanı tanılaması |

| | |
|---|---|
| ![Toplu analiz](reports/figures/uygulama_final/masaustu/103_toplu_analiz.png) | ![Ürün analitiği](reports/figures/uygulama_final/masaustu/104_urun_analitigi.png) |
| ![Model laboratuvarı](reports/figures/uygulama_final/masaustu/105_model_laboratuvari.png) | ![Sistem](reports/figures/uygulama_final/masaustu/111_sistem.png) |

Ekran görüntüleri, çalışan uygulamadan otomatik tarayıcı testiyle alınmıştır. Tablet ve mobil görüntüler
[`reports/figures/uygulama_final/`](reports/figures/uygulama_final/) klasöründedir.

Ölçülen CPU başarımı (Intel i9-13900H):

| Ölçüm | Değer |
|---|---|
| Tekil tahmin (medyan) | 21 ms |
| Toplu çıkarım | 45,8 yorum/sn |
| Model yükleme (sıcak önbellek) | 3,96 s |
| İlk açılışta soğuk yükleme | ≈ 20 s |

## 7. Kurulum

Gereksinimler:

- Python 3.12.
- Windows. Başlatıcılar `.bat` dosyalarıdır; elle başlatma komutları diğer sistemlerde de çalışır, ancak yalnız
  Windows'ta denenmiştir.
- Yaklaşık 3 GB boş disk ve en az 8 GB RAM.
- Çıkarım için GPU gerekmez.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m sentimenttr.storage_boot --install   # önbellek ve geçici dosyalar proje dizininde
```

`requirements-semantic.txt` (CPU PyTorch ve Transformers) yalnız BERTurk modeli için gereklidir.

Uygulamayı başlatmak için:

```powershell
start_sentimenttr.bat
# veya
.\.venv\Scripts\python.exe -m streamlit run src\sentimenttr\app\main.py
```

Uygulama yalnız bu bilgisayarda çalışır (**http://localhost:8501**) ve hiçbir şey indirmez. Sentetik demo yorumları
[`examples/demo_yorumlari.csv`](examples/demo_yorumlari.csv) dosyasındadır. Demo akışı
[demo kılavuzu](docs/g83_canli_demo_kilavuzu.md) belgesindedir.

## 8. Veri ve model dosyalarının edinilmesi

**Veri:**

1. Kaggle sayfasından `trendyol.csv.zip` arşivini indirin. Bunun için bir Kaggle hesabı gerekir.
2. Aşağıdaki komutları sırayla çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.dataset --archive <indirilen_zip_yolu>   # SHA-256 doğrulaması, data/raw/
.\.venv\Scripts\python.exe -m sentimenttr.preprocessing
.\.venv\Scripts\python.exe -m sentimenttr.etl                                       # data/database/reviews.db
.\.venv\Scripts\python.exe -m sentimenttr.splitting                                 # grup tabanlı bölme + parmak izi
```

**Model:** T02 ağırlıkları (≈ 424 MB) Git deposunda yoktur. Akademik teslimde ayrı bir paket olarak verilir:

1. Paketi depo köküne açın. Dosyalar `artifacts\models\g092\T02\` altına gelmelidir.
2. Doğrulamak için `python scripts\model_dogrula.py` komutunu çalıştırın. Komut, 9 dosyanın her birini model kaydındaki
   SHA-256 özetiyle karşılaştırır.

Uygulama, her model dosyasını yüklemeden önce
[`reports/metrics/final_model_registry.json`](reports/metrics/final_model_registry.json) dosyasındaki SHA-256
özetleriyle karşılaştırır. Ayrıntılar ve model yokken uygulamanın davranışı:
[docs/model_dosyalari.md](docs/model_dosyalari.md).

| Durum | Uygulamanın davranışı |
|---|---|
| T02 var | Tahmin sayfaları T02 ile çalışır |
| T02 yok | Tahmin sayfaları açık bir uyarıyla devre dışı kalır. Genel Bakış, Model Laboratuvarı ve Sistem sayfaları kayıtlı sonuçlarla çalışır. Hafif yedek model yerleştirilmişse onunla çalışır ve **o modelin kendi** başarımını gösterir (test 0,652) |
| Veritabanı yok | Ürün analitiği sınırlı çalışır; diğer sayfalar etkilenmez |

## 9. SQL ve defterler

**SQL:**

1. [`sql/schema.sql`](sql/schema.sql): DDL (tablolar, görünümler, anahtarlar). ETL tarafından uygulanır.
2. [`sql/final/`](sql/final/) altındaki S1–S5: beş analitik sorgu.
3. `python scripts\run_final_sql.py`: beş sorguyu çalıştırır ve çıktıları bağımsız bir pandas hesabıyla doğrular.
   Veritabanı gerektirir.
4. [`sql/analysis_queries.sql`](sql/analysis_queries.sql): ek keşif sorguları.

**Defterler** ([`notebooks/`](notebooks/)): defterler çıktısız saklanır. Gerçek sonuçlar
[`reports/metrics/`](reports/metrics/) ve [`reports/figures/`](reports/figures/) altındaki tablo ve grafiklerdedir.

| Sıra | Defter | Ortam |
|---|---|---|
| 1 | `01_veri_analizi.ipynb` | Yerel CPU; doğrulanmış ham CSV gerektirir (`data/raw/trendyol.csv`, §8) |
| 2 | `02_modelleme_ve_model_secimi.ipynb` | Yerel CPU; kayıtlı metrikleri okur |
| 3 | `03_berturk_gpu_egitimi.ipynb` | Colab T4 GPU |
| 4 | `04_nihai_degerlendirme_ve_hata_analizi.ipynb` | Yerel CPU; kayıtlı metrikleri okur |
| — | `05`–`07` (ileri araştırma) | Colab GPU; isteğe bağlı |

01, 02 ve 04 numaralı defterlerin yerel yürütme kaydı:
[`reports/metrics/g27_defter_calistirma.json`](reports/metrics/g27_defter_calistirma.json).

## 10. Testler

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not devenv"     # yeni bir klonda
.\.venv\Scripts\python.exe scripts\model_dogrula.py      # yerleştirilen model dosyalarının SHA-256 doğrulaması
```

- **Geliştirme ortamında** tüm veri ve modellerle: 436/436 test geçti.
- **`devenv` işaretli 2 test** geliştirme makinesine özgüdür (proje `.venv`'i ve sürücü konumu); yeni klonda dışarıda
  bırakılır.
- **Yerel veri veya model gerektiren testler** bu dosyalar yoksa gerekçesiyle atlanır.
- `scripts\g70_butunluk.py`, geliştirme ortamının tamamını (ham veri, bölme manifesti, yerel paketler, Git etiketi)
  denetleyen bir geliştirme aracıdır; yeni bir klonda kullanılmaz.

Testlerin kapsamı:

- sızıntı denetimleri ve bölme parmak izi;
- ölçütler;
- uygulama sayfaları;
- CSV güvenliği;
- salt okunur SQL;
- depo gizlilik kuralları.

## 11. Klasör yapısı

```
src/sentimenttr/            veri doğrulama, ön işleme, ETL, bölme, modelleme, değerlendirme, açıklanabilirlik
  app/                      Streamlit uygulaması
  research/ transfer/       araştırma katmanları (özgün veri hattından yalıtılmış)
  datacentric/ lab/
sql/                        schema.sql (DDL), final/ S1–S5 analitik sorgular
notebooks/                  01–04 ana defterler, 05–07 Colab araştırma defterleri
scripts/                    kanıt üreticileri, kabul testleri, bütünlük denetimi
tests/                      otomatik testler
examples/                   sentetik demo yorumları
docs/                       teknik belgeler (dizin: docs/README.md)
reports/metrics/            toplu deney sonuçları (yorum metni içermez)
reports/figures/            bilimsel şekiller ve uygulama ekran görüntüleri
reports/final_evidence/     deney envanteri, nihai karşılaştırma, ETL/SQL/EDA kanıtları, kabul kayıtları
reports/data_centric_research/  veri odaklı araştırma sonuçları ve deney kaydı
data/  artifacts/           yerel veri, veritabanı ve modeller (Git dışında)
```

## 12. Sınırlılıklar, etik ve gizlilik

**Sınırlılıklar:**

- **Etiketler:** yıldızdan türetilmiştir; puan ile metin çelişebilir. Nötr sınıfı zordur (test F1 0,362).
- **Yakın tekrarlar ve ürün örtüşmesi:**
  - Bölme, tam aynı temizlenmiş metni ayırır.
  - Normalize edilmiş anahtarla bakıldığında, eğitim ve test arasında 327 yakın tekrar anahtarı ortaktır.
  - Anlamsal yakın tekrar aranmamıştır.
  - 735 ürünün 703'ü hem eğitimde hem testte yer alır. Yeni ürünlere ve farklı dönemlere genelleme ölçülmemiştir.
- **Validation iyimserliği:** validation birçok denemede kullanıldı. Nihai başarım test değerleriyle raporlanır.
- **Tek bölme ve tek platform:** çapraz platform genellemesi ölçülmemiştir.
- **Plato:** yaklaşık 0,70'lik validation Macro-F1 bandı gözlenen bir platodur; matematiksel bir üst sınır değildir.
- **Yeniden üretilebilirlik:** GPU eğitimi (fp16, CUDA) bit düzeyinde aynı sonucu garanti etmez.
- **Kapsam:** bu bir yerel prototiptir. Dağıtım, yük testi veya güvenlik sertifikasyonu yapılmamıştır.

**Etik ve gizlilik:**

- Uygulama tamamen yereldir ve yorumları dış servislere göndermez. Yüklenen dosyalar yalnız bellekte işlenir.
- Bu depoda şunlar yoktur: ham yorumlar, veritabanı, satır düzeyi tahminler, satır düzeyi insan etiketleri ve model
  ağırlıkları. Depoda yalnız toplu metrikler ve sentetik örnekler bulunur.

## 13. Belgeler

- [Belge dizini](docs/README.md)
- [Final kanıt dizini](reports/final_evidence/README.md)
- [Deney protokolü](docs/g17_deney_protokolu.md)
- [Literatür incelemesi](docs/literatur_incelemesi.md)
- [Model dosyaları ve teslim](docs/model_dosyalari.md)

## Lisans

Proje kodu için henüz bir yazılım lisansı belirlenmemiştir; bu nedenle tüm hakları saklıdır. Veri kümesinin lisansı
(Kaggle etiketi: MIT) proje kodunun lisansından ayrıdır. BERTurk temel modeli MIT lisanslıdır.

## Yapay zekâ kullanım beyanı

Projenin planlanması, kodlanması ve belgelenmesinde üretken yapay zekâdan (Anthropic Claude, Claude Code) destek
alınmıştır. Raporlanan tüm sonuçlar gerçekten çalıştırılan kodla üretilmiştir.

İnsan doğrulamasında (60 kayıt) etiketleri proje sahibi vermiştir. Bazı kayıtlarda karar öncesinde ChatGPT'ye
danışılmıştır. Hangi kayıtlarda danışıldığı kayıtlı değildir; bu kayıtların yorum metinleri üçüncü taraf bir yapay
zekâ hizmetine iletilmiş olabilir. Claude hiçbir insan etiketi üretmemiş veya değiştirmemiştir.
