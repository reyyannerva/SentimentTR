# G57 — Süre Kısıtlı Transfer Öğrenme ve PEFT Araştırması: Teknik Rapor

**Proje:** SentimentTR (DDI-03) · **Tarih:** 13.12.2026 · **Dal:** `g17-iyilestirme`
**Teslim edilen defter:** `notebooks/07_sentimenttr_final_transfer_learning_colab.ipynb` (Colab GPU, varsayılan 180 dk)

> **Durum.** Bu rapordaki **yeni modellere ait hiçbir başarım sayısı yoktur**: defter henüz GPU'da çalıştırılmadı.
> Raporlanan sayılar üç kaynaktandır: (1) dağıtımdaki T02'nin kayıtlı artefaktları, (2) G37 defter çıktısından
> **kurtarılan** kayıtlar, (3) yerelde CPU'da **ölçülen** doğrulama sonuçları (küçük rastgele modeller; skorları
> anlamsızdır). Her bulgu türüyle etiketlenmiştir: **[doğrulandı]**, **[ölçüldü]**, **[kurtarıldı]**, **[hipotez]**.

---

## 0. Yönetici özeti

* **G37 sonuç ZIP'i kayıp** (`g37_sonuclar_EXTENDED_RESEARCH_20261213_1605.zip`, 1.452,9 MB, 948 dosya, SHA-256
  `a3d59b2d…1253a` — defter çıktısındaki kayda göre). Bilgisayarda, İndirilenler/Masaüstü/D: kökünde **bulunamadı**.
  Çalıştırılmış defterden 69 koşunun özeti, 29 tablo ve 27 grafik **kurtarıldı** (§1). G37 eğitimi yeniden başlatılmadı.
* **G37'nin kesin sonucu [kurtarıldı]:** 11 tam koşunun hiçbiri T02'yi güvenilir biçimde geçmedi. Val Macro-F1 aralığı
  0,6757–0,6911, T02 0,6922; 21 karşılaştırmanın tümünde Holm p = 1,0.
* **Yeni araştırma (G57):** en çok **üç** birincil aday, koşullu tek doğrulama koşusu ve T02 ile füzyon:
  * **K1** — Qwen3-1.7B-Base + LoRA (kod çözücü); yedeği Qwen3-0.6B.
  * **K2** — yalnız fit metinleriyle TAPT ve [UNK] emoji belirteçleri eklenmiş BERTurk, T02 tarifiyle.
  * **K3** — XLM-RoBERTa large, katman bazlı LR azaltımıyla tam ince ayar.
* **Bütçe:** 180 dk (FAST 90 dk); bütçe sıkı biçimde zorlanır (§6).
* **Eğitim döngüsü yeniden yazıldı [doğrulandı]:**
  * AMP ile zamanlayıcı senkronu ve kısmi gradyan birikimi doğru çalışıyor.
  * Ara durumdan devam etmek bit düzeyinde eşdeğer sonuç veriyor.
  * LoRA gradyan akışı ve bağdaştırıcıyı kaydedip yükleme doğru.
  * Bu davranışların her biri birim testiyle kanıtlandı (§5, §8).
* **Kalıcılık:** her aday bittiği anda SHA-256 manifestli ara paket üretilir ve indirilir; isteğe bağlı olarak Drive'a da
  kopyalanır. G37'deki "tek büyük ZIP kayboldu" hatası tekrarlanamaz.
* **Beklenti [hipotez]:**
  * G56'ya göre darboğaz, 2★/3★/4★ metinlerinin temsil uzayında örtüşmesidir.
  * Daha güçlü ön eğitim ve füzyon bu örtüşmeyi **kısmen** azaltabilir.
  * Nötr F1 ≥ 0,80 ve Macro-F1 ≥ 0,85 hedeflerine bu veriyle ulaşmayı mevcut kanıtlar desteklemiyor.
  * Hiçbir kazanç garanti edilmez.

---

## 1. G37 sonuçlarının kurtarılması

**Kaynak:** `D:\06_sentimenttr_advanced_research_colab.ipynb` (6,28 MB). Kullanıcının eklediği dosya ile SHA-256 aynı:
`50dc48e7…08054`.

**Araç:** `scripts/g57_g37_kurtarma.py`. Salt-okunurdur, defteri değiştirmez.

**Çıktılar:** `reports/g37_kurtarma/` altında.

### 1.1 Kurtarılan artefaktlar [kurtarıldı]

| Artefakt | Dosya | İçerik |
|---|---|---|
| Hücre çıktıları (metin) | `hucre_ciktilari.md` | 35 kod hücresinin tüm stream/tablo çıktıları; tqdm satırları son duruma indirgendi |
| Koşu özeti | `g37_kosu_ozeti.csv` | 69 satır: her koşu için dev/val Macro-F1, val Nötr ve Olumsuz F1, süre (54 pilot, 11 tam, 4 tohum) |
| Tablolar | `tablolar/*.csv` (29) | merkezi sonuç tablosu, genelleme açığı/erken durdurma, veri haritası bölgeleri, karar kuralları, topluluklar, bootstrap+Holm (21 satır), tohum özeti, 5 yıldız/QWK, kayıt defteri (54 aday), önceki/reddedilen |
| Grafikler | `grafikler/*.png` (27) | sınıf dağılımı, uzunluk, çelişkili metinler, Nötr örüntüleri, öğrenme eğrileri (6), karışıklık matrisleri, kalibrasyon, ablasyon, tohum, temsil (PCA/t-SNE), Pareto |
| Envanter | `envanter.json` | kaynak SHA, bölüm/hücre eşlemesi, kurtarılamayanlar |
| Ortam ve ölçüm | (hücre çıktısı) | Tesla T4, torch 2.14.1+cu130, fp16; BERTurk 0,112 sn/adım, tepe 2,52 GB, değerlendirme 958 metin/sn |

### 1.2 Kurtarılamayan artefaktlar

| Artefakt | Neden | Sonuç |
|---|---|---|
| Model ağırlıkları (tam koşuların `best/`) | defter çıktısında yok | G37 modelleri kullanılamaz; füzyona katılamaz |
| Koşu başına dev/val log-olasılıkları ve tahminler | yalnız ZIP'teydi | yeni karşılaştırma, kayıp tahminler incelenmiş gibi yapılmadan yalnız T02 + yeni adaylarla yapılır |
| Kontrol noktaları, optimizer/zamanlayıcı durumları | yalnız diskteydi | G37 devam ettirilemez (zaten gerekmiyor) |
| Koşu başına geçmiş CSV'leri | yalnız grafik olarak var | eğriler görsel olarak mevcut, sayısal değil |
| `analiz_ozeti.json`, sonuç ZIP'indeki diğer 900+ dosya | yalnız ZIP'teydi | tablolarda gösterilenler dışında yok |

### 1.3 Kurtarılan temel sonuçlar [kurtarıldı]

| Deney | dev Macro-F1 | val Macro-F1 | val Nötr F1 | val Olumsuz F1 | Δval vs A00 | dk |
|---|---|---|---|---|---|---|
| E03 çoklu örnek dropout ×5 | 0,7028 | **0,6911** | **0,393** | 0,715 | +0,0064 (GA [−0,003; +0,015]) | 9,8 |
| E04 R-Drop | 0,6981 | 0,6877 | 0,387 | 0,716 | +0,0030 | 11,2 |
| D02 Türkçe ELECTRA | 0,7008 | 0,6873 | 0,389 | 0,709 | +0,0026 | 7,8 |
| A00 (T02 tarifi, kontrollü tekrar) | 0,6983 | 0,6847 | 0,382 | 0,706 | 0 | 9,5 |
| D01 BERTurk 128k | 0,7036 | 0,6845 | 0,386 | 0,705 | −0,0002 | 12,8 |
| I04 veri haritası ağırlığı | 0,6968 | 0,6757 | 0,360 | 0,702 | −0,0090 | 9,5 |

Ek kayıtlar:

* **Tohum oynaklığı:** A00 0,6847 / 0,6885 / 0,6851 (ortalama 0,6861 ± 0,0021); D01 0,6845 / 0,6842 / 0,6852.
* **T02'ye karşı:** hiçbir aday güvenilir biçimde iyi değil. G01, I03, I04 ve C08'in GA'ları tümüyle 0'ın altında.
* **Topluluklar:** 4 üyeli dev-ağırlıklı topluluk val 0,6879. Hata korelasyonu 0,80, anlaşmazlık %3,6.
* **Kalibrasyon:** ECE 0,031'den 0,023'e düşüyor (A00).
* **Çelişkili gruplar:** bu gruplarda doğruluk 0,844, diğerlerinde 0,924.
* **Pilot:** en iyi val TabiBERT 0,6831 (D03). En kötü F01, 0,5916; Nötr F1 0,112, mekanizma çöküşü.
* **Toplam süre:** G37 ≈ 288 dk eğitim, 11:00–16:00.

**Yorum [ölçüldü]:**

* Kayıp, örnekleme, ön işleme, kodlayıcı (~110M), düzenlileştirme ve gürültü aileleri **tükenmiştir**.
* Tüm farklar tohum oynaklığı ve dev SH'si (≈0,007) mertebesindedir.
* Bu nedenle G57 bu aileleri tekrarlamaz.

---

## 2. Çıta: T02 [doğrulandı]

| Kaynak | Accuracy | Macro-F1 | Olumsuz F1 | Nötr F1 | Olumlu F1 |
|---|---|---|---|---|---|
| Test (G10, bir kez) — `t02_reference.json` | 0,9183 | 0,6773 | 0,7042 | 0,3617 | 0,9659 |
| İstenen değerler | 91,83% | 67,73% | 70,40% | 36,20% | 96,60% |

Değerler artefaktlarla tutarlı; yuvarlama farkları ±0,0003 içinde.

**Bu defterin karar prosedürüyle yeniden hesap [ölçüldü]:**

| | Macro-F1 |
|---|---|
| dev, ham | 0,6939 |
| dev, çapraz uydurulmuş ofset (dürüst tahmin) | 0,6807 |
| val, ham | 0,6922 |
| val, dev-ofsetli | 0,6938 (Nötr F1 0,4051) |

Dev ham skoru iyimserdir, çünkü T02'nin kontrol noktası dev'de seçildi.

---

## 3. Aday seçimi: neden bu üçü?

### 3.1 Kanıt zinciri

1. **G56 [ölçüldü]:**
   * Eğitim döngüsünde başarımı düşüren hata yok.
   * fit 0,835 ↔ dev 0,694.
   * Nötr temsili val'de ayrışmıyor (siluet −0,20).
   * Donmuş temsil üzerinde dokuz yöntem T02'yi geçemedi.
   * Eşik doymuş.
   * Sonuç: darboğaz **temsil + etiket belirsizliği**.
2. **G37 [kurtarıldı]:** altı farklı ~110M kodlayıcı ve onlarca kayıp/örnekleme varyantı aynı bantta kaldı. Hata
   korelasyonu 0,80 olduğu için topluluk kazancı da yok.
3. **Kalan kaldıraçlar:**
   * (a) Ölçeği ve verisi kat kat büyük, **farklı** ön eğitim (K1, K3).
   * (b) Alan uyarlaması (K2).
   * (c) T02'den farklı hata yapan bir modelle füzyon (hepsi).

### 3.2 Adaylar

| | K1 | K2 | K3 |
|---|---|---|---|
| Model | `Qwen/Qwen3-1.7B-Base` (yedek `Qwen3-0.6B-Base`) | `dbmdz/bert-base-turkish-cased` + TAPT | `FacebookAI/xlm-roberta-large` |
| Lisans | Apache-2.0 | MIT | MIT |
| Ön eğitim | 36T belirteç, 119 dil (Qwen3 raporu) | Türkçe web (35 GB) + 6–8 dk fit MLM | CC-100 2,5 TB, 100 dil |
| İnce ayar | LoRA r=16, α=32, dropout 0,05; q,k,v,o,gate,up,down; başlık tam | tam; LR 2e-5; 3 epok | tam; LR 1e-5; katman azaltımı 0,9; ≤ 2 epok |
| Eğitilebilir parametre | 17.438.723 (≈%1,0); 0.6B: 10.095.619 [yapılandırmadan hesaplandı] | ≈110,6 M (+ eklenen emoji gömmeleri) | ≈560 M |
| Girdi görünümü | özgün harf düzeni (maskeli) | küçük harf (T02 ile aynı) | özgün harf düzeni (maskeli) |
| max_len | fit'in %99 yüzdeliği, ≤ 128 (uygunluk aşamasında) | 72 (T02) | %99 yüzdelik, ≤ 128 |
| Parti | 16 × 2 birikim = 32 | 32 | 32 |
| Duyarlık (T4) | fp16 dondurulmuş temel, fp32 LoRA + başlık, GradScaler | fp16 AMP | fp16 AMP |
| Tahmini GPU belleği [hipotez] | ≈6–8 GB (3,4 GB ağırlık + gradyan denetim noktası) | ≈3 GB (G37 ölçümü 2,96) | ≈11–13 GB (16 B/parametre + etkinlik) |
| Süre üst sınırı (FINAL) | 50 dk | 22 dk (TAPT ≤ 8 dk dahil) | 45 dk |

LoRA eğitilebilir parametre formülü küçük bir Qwen3 modelinde peft sayımıyla doğrulandı: 11.136 = 11.136. Gerçek
sayıyı defterin uygunluk aşaması yazdırır.

### 3.3 İlk eğitilecek model: K1 — gerekçe

* K1, G37/G56'da hiç sınanmamış tek bilgi kaynağıdır.
* En yüksek potansiyel ve en yüksek belirsizlik birlikte K1'dedir.
* Uygunluk aşaması K1'i birkaç dakikada eleyebilir: fp16'da sonlu olmayan kayıp, gradyan akışı yok ya da < 0,5 epok
  sığması. Bu durumda önce 0.6B yedeği denenir; yine olmazsa bütçe K2/K3'e kalır. Sonraki adaylar için her birine 10 dk
  ayrılır, bu süre K1'e verilmez.

### 3.4 Reddedilenler (gerekçeli; `candidates.REJECTED`)

| Yöntem | Gerekçe |
|---|---|
| Kayıp / örnekleme / eşik varyantları | G37: 54 pilot + 11 tam koşu, kazanç yok (Holm p = 1,0) |
| Agresif azınlık çoğaltma | Nötr bilgisini artırmaz; aynı 3.249 kayıt 12–21× tekrarlanır (G56) |
| SupCon, iki aşamalı temsil öğrenimi | G37 H01–H04'te kazanç yok |
| cRT, kNN, Nötr uzmanı, güvenilirlik ağırlığı (donmuş temsil) | G56'da dokuz yöntem başarısız |
| Çok prototipli başlık | ek kanıt yok; G56 komşuluk analizi olumsuz |
| R3F / SMART / R-Drop / SAM | ≈2× hesap; G37-E04 yalnız +0,003 |
| İstemle LLM, serbest metin üretimi | Karakaş & Şimşek (2026): Türkçe 3 sınıfta istemle LLM'ler BERTurk'ün gerisinde ve Nötr'ü kutuplara itiyor |
| 3B+ kod çözücüler, zorunlu QLoRA | T4'te 180 dk'da < 1 epok [hipotez]; QLoRA yalnız OOM yedeği |
| Uzun DAPT / sıfırdan dil modeli | bütçe dışı |
| mmBERT (2025) | base boyutu; Türkçe için XLM-R large'a üstünlüğü doğrulanamadı; K3 ile aynı rolü üstlenirdi |
| Dış veri, sentetik veri, LLM etiketleri, yeniden etiketleme | proje kuralları |

### 3.5 İstenen dört yöntemin konumu

* **İki aşamalı temsil öğrenimi ve sınıflandırıcı yeniden dengeleme:** G56'da sınandı ve başarısız oldu. Tekrar edilmez.
* **Güvenilirlik ağırlıklı örnekleme:** G37-I03/I04 ve G56'da sınandı ve başarısız oldu. Tekrar edilmez.
* **Nötr uzman model:** G56'da dev'in seçtiği λ = 0 çıktı. Tekrar edilmez.
* **Alan uyarlamalı ön eğitim:** hiç denenmemişti. K2'de **kısa TAPT** olarak uygulanır. Uzun DAPT bütçe dışıdır.

---

## 4. Literatür kanıt matrisi

Okuma düzeyi: aksi belirtilmedikçe özet ve yöntem bölümü düzeyindedir; tam metin incelemesi işaretlenmiştir.

| Kaynak | Yöntem / iddia | Bizdeki ölçülmüş arıza ile ilişki | Kullanım |
|---|---|---|---|
| Hu vd. 2021, *LoRA* (arXiv 2106.09685) | düşük ranklı güncelleme, B = 0 başlangıcı | 1,7B modeli T4'te eğitilebilir kılar | K1 |
| Dettmers vd. 2023, *QLoRA* (arXiv 2305.14314) | 4-bit NF4 + LoRA | yalnız bellek yetmezse | K1 OOM yedeği |
| Qwen3 Teknik Raporu (arXiv 2505.09388), Qwen blogu | 36T belirteç, 119 dil; 0.6B/1.7B Apache-2.0 | ~110M kodlayıcılardan farklı, çok daha geniş ön eğitim | K1 |
| arXiv 2512.12677 (2025), *Fine-Tuning Causal LLMs for Text Classification* | son belirteç gömmesi + başlık + LoRA, talimat tabanlı ince ayardan iyi | sınıflandırma başlıklı formülasyon | K1 başlığı |
| HF blogu: LoRA ile RoBERTa / Llama 2 / Mistral karşılaştırması | 7B kod çözücüler LoRA ile RoBERTa-large'ı geçebilir; küçük ölçek belirsiz | 1–2B için kanıt zayıf → K1 bir **hipotezdir** | risk notu |
| Karakaş & Şimşek 2026 (arXiv 2606.29614; SIU 2026) | Türkçe 3 sınıflı e-ticaret: ince ayarlı BERTurk > istemle LLM; LLM'ler Nötr'ü kutuplara iter | Nötr sorunu literatürde de var; istemle sınıflandırma reddedildi | ret gerekçesi |
| Gururangan vd. 2020, *Don't Stop Pretraining* (ACL) | TAPT: görev metinleriyle MLM, küçük veride tutarlı kazanç | BERTurk genel web ↔ Trendyol yorum dili; [UNK] emojiler | K2 |
| Conneau vd. 2020, *XLM-R* (ACL) | CC-100, 560M large | farklı belirteçleyici ve ön eğitim → füzyon çeşitliliği | K3 |
| Schmitt & Schweter 2026, *SindBERT* (SIGTURK; arXiv 2510.21364) | Türkçe large modellerde tutarlı ölçek avantajı yok; BERTurk rekabetçi | K3'ten tek başına büyük kazanç beklenmemeli | beklenti ayarı |
| Howard & Ruder 2018; Sun vd. 2019 | katman bazlı (ayrımcı) LR | büyük kodlayıcıda alt katman bilgisini koruma | K3 |
| Inoue 2019, *Multi-Sample Dropout* | k dropout maskesi, ucuz başlık düzenlileştirmesi | G37-E03'te en iyi tam koşu | ortak başlık |
| Kang vd. 2020 (cRT), Khosla vd. 2020 (SupCon) | ayrık temsil ve sınıflandırıcı; karşıtsal temsil | G56 / G37'de sınandı, başarısız | reddedildi |

---

## 5. Eğitim döngüsü doğruluğu (`src/sentimenttr/transfer/trainer.py`)

**AMP ve zamanlayıcı senkronu (G56'da doğrulanan hata) [doğrulandı]:**

* `optimizer_step` ölçeğin düşüp düşmediğine bakar. Zamanlayıcı **yalnız** uygulanan güncellemeden sonra ilerler.
* Atlanan ve başarılı güncellemeler ayrı sayılır ve canlı tabloda gösterilir.
* bf16/fp32'de sonlu olmayan gradyan normu da güncellemeyi atlatır.
* Atlanan güncellemeler %20'yi aşarsa (≥ 100 adımdan sonra) koşu durur. Bütçe korunur ve varsa yedek model denenir.
* Test `overflow_sync`: inf zorlandığında ağırlıklar değişmiyor, `last_epoch` 0 kalıyor, ölçek 65.536'dan 32.768'e
  iniyor ve PyTorch'un sıra uyarısı **oluşmuyor**.

**Gradyan birikimi [doğrulandı]:**

* Normalizasyon, adımdaki tüm mikro-partilerin ağırlık toplamıyla yapılır.
* Eksik son grupta gradyan, tek partideki `cross_entropy(weight=w)` ile aynıdır. En büyük fark 5,6e-17.
* Not: notebook 05 ile 06 arasındaki `grad_accum` anlam farkı G57'de yoktur. Tek tanım geçerlidir: etkin parti =
  `batch_size × grad_accum`.

**Kayıp [doğrulandı]:** bağımsız numpy hesabıyla eşit (2,0728840562607456). Çift duyarlıklı `gradcheck` geçti.

**Isınma [doğrulandı]:** LR 0 → 0,25 → … → 1 → doğrusal olarak 0'a iniyor.

**Plan [doğrulandı]:**

* Toplam adım = min(epok sınırı, ölçülen sn/adım ile süre sınırına sığan adım).
* Zamanlayıcı bu toplama göre kurulur, LR gerçekten sıfıra iner.
* Her epok yeniden karıştırılır. Epok sonundaki eksik grup korunur ve her kayıt epok başına tam bir kez görülür.

**Devam [doğrulandı]:**

* Atomik kontrol noktası şunları içerir:
  * eğitilebilir ağırlıklar;
  * optimizer, zamanlayıcı ve ölçekleyici durumları;
  * RNG (Python, numpy, torch, cuda);
  * sayaçlar ve geçmiş.
* İmza = yapılandırma + veri parmak izi + plan + max_len + TAPT ağırlık SHA'sı.
* "6 adım kesintisiz" ile "3 + devam + 3" arasında ağırlık farkı **0,0**.
* Bu test sırasında bulunan durum: küçük test belirteçleyicisinin eğitimi deterministik değildi. Düzeltme olarak devam
  her zaman koşunun kendi kayıtlı belirteçleyicisini kullanır.
* Kontrol noktası sıklığı: PEFT'te her değerlendirme; tam ince ayarda < 300M parametre için her 2, daha büyüklerde her 3
  değerlendirme. XLM-R large optimizer durumu ≈7 GB'tır ve bu yazma süresi de bütçeden düşer.

**LoRA [doğrulandı]:**

* Yalnız `lora_*` ve başlık eğitilebilir.
* İlk geri yayılımda 14/14 B matrisi sıfırdan farklı gradyan alıyor. A'nın ilk gradyanı B = 0 olduğundan sıfırdır; bu
  beklenen davranıştır.
* Temel ağırlıklar değişmiyor.
* Bağdaştırıcı kaydedilip yeniden yüklendiğinde tahmin farkı 0,0.
* Her hedef modülün mimaride gerçekten bulunduğu kontrol edilir; bulunmayan hedef hata verir.

**fp16 + LoRA [doğrulandı]:** eğitilebilir parametreler fp32 değilse model kurulumu hata verir, çünkü GradScaler fp16
gradyanları ölçekten çıkaramaz.

---

## 6. Bütçe ve durma kuralları

### Bütçe

* **Profiller:** FINAL_RESEARCH 180 dk (varsayılan), FAST_RESEARCH 90 dk, SMOKE_TEST 15 dk. RESUME kalan onaylı bütçeyle
  sürer. OPTIONAL_EXTENSION en çok +60 dk'dır ve yalnız `EK_SURE_ONAY = True` ile eklenir; aksi hâlde hata verir.
* **Sayılan:** bütünlük testleri, model kartı ve indirme, TAPT, uygunluk ölçümü, eğitim, değerlendirme, füzyon ve dışa
  aktarma.
* **Sayılmayan:** paket yükleme ve pip kurulumu (GPU hesabı değildir; birkaç dakika).
* Harcanan süre her değerlendirmede `butce.json`'a yazılır. Drive açıksa oturumlar arası birikir.
* **Rezerv:** dışa aktarma için 8 dk.
* **Aday üst sınırı:** min(aday sınırı, kullanılabilir süre − kalan adaylar × 10 dk). Kullanılabilir süre 10 dk'nın altına
  düşen aday **atlanır** ve gerekçesi kaydedilir.

### Eğitim ne zaman durur?

Aşağıdakilerden ilki gerçekleştiğinde:

* planlanan adımlar biter (LR 0'a iner);
* 3 değerlendirme boyunca dev çapraz ofset skoru iyileşmez;
* aday üst sınırı veya bütçe sonu gelir (son nokta da ölçülür, en iyi nokta korunur);
* fp16 kararsızlığı oluşur.

### Deney sayısı

* FINAL: en çok 3 birincil aday + en çok 1 doğrulama.
* K1 uygunsuzsa yerine K1b denenir; bu K1'in yerini alır, ek deney sayılmaz.
* TAPT ayrı bir deney değil, K2'nin bir aşamasıdır.

### Devam ölçütü

İkinci tohum yalnız şu durumda çalıştırılır: en iyi adayın dev çapraz ofset skoru T02'den ≥ +0,010 yüksekse **veya** T02
ile füzyonu ≥ +0,010 kazandırıyorsa, **ve** ölçülen süre + 4 dk kullanılabilir bütçeye sığıyorsa. Eşik, G56'daki
eşleştirilmiş dev SH'sinin (≈0,007) yaklaşık 1,5 katıdır.

---

## 7. Model seçim protokolü

1. **Kontrol noktası (yalnız dev):**
   * Dev, metin grubuna göre deterministik iki kata bölünür.
   * Ofsetler bir katta uydurulup diğerinde uygulanır.
   * Ölçüt, birleşik tahminlerin Macro-F1'idir (`dev_cf_f1`).
   * Ham argmax ve dev NLL ayrıca kaydedilir.
   * Bir test, bir katın tahmininin kendi etiketlerinden bağımsız olduğunu doğrular.
2. **Karar kuralı:** ofsetler tüm dev'de uydurulur ve validation'a **bir kez** uygulanır. Ham sonuç yan yana raporlanır.
3. **Füzyon:**
   * T02 ve en çok 3 aday katılır.
   * Olasılık simpleksinde 0,1 ızgara ile ağırlık ve ofset dev'de uydurulur.
   * Dürüst dev tahmini çapraz uydurmayla elde edilir.
4. **Karşılaştırma:**
   * T02 ile aynı prosedür kullanılır (T02 de dev-ofsetli: val 0,6938).
   * Eşleştirilmiş metin grubu bootstrap'i (2.000 tekrar) ve tüm adaylar + füzyon üzerinde Holm düzeltmesi uygulanır.
5. **Terfi ölçütleri (önceden sabit):** aşağıdakilerin **tamamı** gerekir:
   * GA alt sınırı > 0 ve p_Holm < 0,05;
   * hiçbir sınıfın F1'i 0,01'den fazla düşmez;
   * Nötr kesinliği 0,03'ten fazla düşmez;
   * dev çapraz ofset skoru T02'ninkinden yüksektir.

   Uygunluk otomatik dağıtım **değildir**.
6. **Test:** yalnız tahmin prosedürünün tamamı kilitlendikten sonra ve proje sahibinin açık onayıyla ölçülür. G57
   testlere dokunmaz.
7. **Raporlama:** yalnız doğruluk değil; şunlar da raporlanır:
   * en düşük sınıf F1, Nötr kesinlik ve duyarlılık, dengeli doğruluk, ECE, NLL;
   * çıkarım maliyeti: eğitilebilir ve toplam parametre, bellek, değerlendirme hızı.

---

## 8. Ölçülmüş doğrulama sonuçları (yerel, CPU)

| Denetim | Sonuç |
|---|---|
| `pytest tests/test_transfer.py` | **25/25 geçti** |
| Tüm regresyon (`pytest`) | **378 geçti**, 0 başarısız (G57 öncesi testler değiştirilmedi veya zayıflatılmadı) |
| Uçtan uca duman testi (`scripts/smoke_test_g57.py`) | geçti: paket SHA → **yalnız paket içi kaynak kodla** ayrı süreçte SMOKE_TEST → 2 ara paket + son paket → yerel içe aktarma; yeniden hesap uyuşmazlığı yok; zamanlayıcı sıra uyarısı 0 (`reports/metrics/g57_duman_testi.json`) |
| Defterin yerel yürütmesi (`scripts/run_notebook_07_local.py`) | 26/26 hücre hatasız (SMOKE_TEST, CPU); tek stderr çıktısı: yerel tqdm/ipywidgets uyarısı (`reports/metrics/g57_defter_yerel_yurutme.json`) |
| Colab paketi | 7,5 MB; gizlilik denetimi geçti (artık e-posta/URL/telefon/@ kalıbı 0; yasak sütun yok; test yok); veri parmak izi `75bc592847c3` (G37 ile aynı) |
| Korunan artefaktlar | G37 ZIP SHA `b7ac7aa2…` değişmedi; 06 defteri, `lab/*`, `research/*`, T02 ve uygulama değiştirilmedi |

**Yalnız GPU'da doğrulanabilecekler [hipotez / doğrulanmadı]:**

* fp16'da gerçek taşma sıklığı ve Qwen3'ün fp16 sayısal kararlılığı (uygunluk aşaması sınar).
* Gerçek bellek ve hız: K1 için 50 dk'ya kaç epok sığdığı.
* Colab'daki transformers sürümüyle API uyumu (bütünlük testi sınar).
* Gerçek modellerde belirteç verimliliği.
* Ara paketlerin tarayıcıya indirilmesi.
* XLM-R large ince ayarının kararlılığı.
* Aday başarımları.

---

## 9. Sınırlılıklar ve dürüst beklenti

* **Validation geliştirme verisidir:** G17–G56 boyunca defalarca incelendi, bağımsız test değildir.
* **Etiket belirsizliği [ölçüldü, G56]:** 3★ yıldız ↔ metin uyumsuzluğu var; yıldız merkezleri arasındaki kosinüs
  benzerliği 2–3★ için 0,75, 3–4★ için 0,85. Bu, model bağımsız bir tavan oluşturur.
* **Füzyon üst sınırı [ölçüldü, G56]:** "herhangi bir model doğru" Nötr duyarlılığı 0,592'dir. Füzyonun bile Nötr'de
  tavanı vardır.
* **Doğrulama koşusu koşulludur:** tek tohumlu sonuçlar ±0,002–0,005 oynar.
* **Olası sonuç [hipotez]:**
  * Sayısal kazanç beklentisi **verilmez**.
  * Ölçülmüş tek referans G56'dır: aynı ailedeki mevcut modellerin füzyonu val'de yalnız ≈ +0,001 kazandırdı. G37
    topluluğu ise T02'nin gerisinde kaldı.
  * Farklı ön eğitimli bir modelin (K1/K3) hata çeşitliliği getirmesi **umulur ama ölçülmemiştir**.
  * Hiçbir aday terfi ölçütlerini sağlamazsa **T02 korunur**.
  * Her iki sonuç da bilimsel olarak geçerli ve raporlanabilir.

## 10. Dosyalar

* **Kod:** `src/sentimenttr/transfer/`
  * `data`, `budget`, `candidates`, `models`, `trainer`, `tapt`, `evaluation`
  * `persist`, `selftest`, `pipeline`, `package`, `importer`
* **Defter:**
  * `notebooks/07_sentimenttr_final_transfer_learning_colab.ipynb`
  * Üreteci: `scripts/build_notebook_07.py`
* **Paket:** `data/export/sentimenttr_g57_colab_paketi.zip` + `.manifest.json` (Git dışı)
* **Doğrulama betikleri:**
  * `scripts/smoke_test_g57.py`
  * `scripts/run_notebook_07_local.py`
  * `tests/test_transfer.py`
* **Kurtarma:**
  * `scripts/g57_g37_kurtarma.py`
  * `reports/g37_kurtarma/`
* **Kılavuz:** `docs/g57_colab_kilavuzu.md`
