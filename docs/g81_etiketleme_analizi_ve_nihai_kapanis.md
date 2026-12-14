# G81 — Etiketleme sonuçlarının bilimsel analizi ve nihai teknik kapanış

Tarih: 14 Aralık 2026 · Dal: `g17-iyilestirme` · Analiz betiği: `scripts/g81_etiketleme_analizi.py`

## 1. Özet

Proje sahibi, A60 kuyruğundaki 60 kaydın tamamını etiketledi. Etiketler eksiksiz ve geçerli: tekrar yok, kuyruk dışı
kayıt yok, geçersiz değer yok.

**Çalışmanın niteliği.** Bu bir **yapay zekâ danışmanlı, tek değerlendiricili doğrulamadır**:

- Değerlendirici, bazı kayıtlarda ChatGPT'ye danıştığını beyan etti. Nihai kararları kendisi verdi.
- Hangi kayıtlarda danışıldığı kayıtlı değildir.
- Bu nedenle çalışma **tamamen bağımsız veya kör insan etiketlemesi değildir**.
- Arayüz düzeyinde gizleme vardı: yıldız, özgün etiket ve model tahmini etiketleme sırasında gösterilmedi.

**Ana sonuçlar (A60 örneklem-içi, n = 60):**

| Karşılaştırma (referans: değerlendiricinin dilsel duygu etiketi) | Uyum [%95 GA] | Cohen κ [%95 GA] | Macro-F1 |
|---|---|---|---|
| Yıldızdan türetilen etiket | 0,733 [0,610; 0,829] | 0,577 [0,439; 0,709] | 0,648 |
| OOF TF-IDF+LR (kaydı eğitimde görmedi) | 0,783 [0,664; 0,869] | 0,648 [0,501; 0,786] | 0,718 |
| T02 (bu kayıtlarla **eğitildi**; iyimser) | 0,817 [0,701; 0,894] | 0,708 [0,560; 0,842] | 0,752 |

**Temel bulgular:**

- **3★ kayıtlar:** Değerlendirici 12 kaydın yalnızca 3'ünü Nötr buldu (uyum %25; Wilson GA %9–%53). 6'sını Olumsuz,
  3'ünü Olumlu etiketledi.
- **Nötr sınıfı:** Yıldız etiketinin Nötr F1 değeri, insan etiketine göre yalnızca 0,286.
- **Uç yıldızlar:** 1★ ve 5★'da uyum yüksek (11/12 ve 12/12).
- **Memnuniyet–yıldız ilişkisi:** Algılanan memnuniyet yıldızla güçlü sıra korelasyonu gösteriyor (Spearman
  ρ = 0,833). Ancak tam eşleşme yalnızca %56.
- **Model seçimi:** T02 korunur. Model seçimini değiştirecek bir kanıt yok.

## 2. Etiketleme doğrulaması

| Denetim | Sonuç |
|---|---|
| Etiketli / kuyruk | **60 / 60** |
| Eksik kayıt | 0 |
| Tekrarlı `review_id` | 0 |
| Kuyruk dışı `review_id` | 0 |
| Etiketleyen sayısı | 1 (`inceleyen1`) |
| Geçersiz duygu / memnuniyet / güven / işaret değeri | 0 / 0 / 0 / 0 |
| Boş gerekçe | 0 |
| Süre | 13:46–14:13, ≈ 27 dk (ortalama ≈ 27 sn/kayıt) |
| "Karar verilemiyor" | dilsel duygu 0; memnuniyet 1 (#30) |

**İç tutarlılık uyarıları.** Bunlar yalnızca raporlanır; etiketler değiştirilmedi:

- **#13 (2★):** Etiket Olumsuz, memnuniyet 1. Gerekçe ise "Açıkça memnuniyet ifadesi." Metin açıkça bir şikâyet
  ("Küçük geldi … açılıyor"). Büyük olasılıkla yalnızca gerekçe alanında bir yazım kayması var. Etiketin kendisi metinle
  tutarlı.
- **#10 (3★):** Gerekçe "Hem beğeni hem şikâyet içeriyor", ama "Karışık duygu" kutusu işaretli değil. Bu kayıt örneklemin
  en düşük güvenli kaydı (güven 2).

**Gerekçe kalıpları.** 60 gerekçenin %82'si benzersiz. En sık kalıp "Açıkça beğenmeme ifadesi" (noktalı ve noktasız
biçimleriyle 9 kez). Kalıplaşmış gerekçeler, kararın nedenini sınırlı ölçüde belgeler.

## 3. Örneklem tasarımı

| Özellik | Değer |
|---|---|
| Veri bölümü | Yalnızca **fit** (eğitim bölümünün dev dışı kısmı). Dev 0, validation 0, test 0 (doğrulandı) |
| Üst kuyruk | `A_temsili`: fit'ten yıldıza göre tabakalı rastgele 5 × 30 = 150 kayıt (tohum 42), karıştırılmış (G63) |
| A60 | A_temsili'nin karışık sırasında her yıldızdan ilk 12 kayıt → 5 × 12 = 60 (G76). A60 ⊂ A_temsili |
| fit'in doğal yıldız payı | 1★ %3,7 · 2★ %1,8 · 3★ %4,9 · 4★ %11,6 · 5★ %78,0 |
| Sonuç | 3★ ve düşük yıldızlar fazla temsil edilir. Ham oranlar **örneklem içindir**. "Ağırlıklı" değerler, yıldız payına göre yaklaşık düzeltmedir (5★ kayıt ağırlığı ≈ 3,9; yüksek varyans) |

**Karşılaştırılan model tahminleri:**

- **T02:** Bu 60 kayıt için yalnızca çıkarımla üretildi; model eğitilmedi. Model yüklenirken SHA-256 doğrulaması yapıldı.
  A60 kayıtları T02'nin **eğitim verisindedir**. Bu yüzden T02 karşılaştırması örneklem-içi ve iyimserdir.
- **OOF TF-IDF+LR:** G63'te 5 katlı, grup-ayrık çapraz doğrulama ile üretildi (P2, C = 0,25). Tahmin eden model bu kaydı
  eğitimde görmedi. Etiket kalitesi analizinde kullanılan modeldir ve daha dürüst bir model karşılaştırması sağlar.

## 4. Yöntemsel durum ve K1/R15

### 4.1 Doğru tanım

"**A60 — yapay zekâ danışmanlı, tek değerlendiricili insan doğrulaması (n = 60).**"

- **Değerlendirici:** Proje sahibi (`inceleyen1`). Proje hipotezlerini bildiği için beklenti yanlılığı mümkündür.
- **Arayüz gizlemesi:** Yıldız, özgün etiket, model tahmini ve güven gösterilmedi. Bu, G81 öncesinde doğrulandı: gizli
  sütunlar değiştirildiğinde ekran birebir aynı kaldı. Karşılaştırma ekranı yalnızca 60/60 sonrasında açıldı.
- **Yapay zekâ danışmanlığı:** Bazı kayıtlarda ChatGPT'ye danışıldı (kullanıcı beyanı). Nihai kararlar
  değerlendiricinindir. Hangi kayıtlarda danışıldığı ve danışmaya ne iletildiği kayıtlı değildir.
  - Bu nedenle etiketler "bağımsız insan yargısı" olarak sunulamaz.
  - Bir dil modelinin yönlendirmesi, sonuçları model-benzeri bir okumaya kaydırmış olabilir.
  - Yorum metinleri üçüncü taraf bir hizmete iletilmiş olabilir. Bu bir veri işleme notu olarak yapay zekâ kullanım
    beyanına eklenmelidir.
- **Claude:** Hiçbir etiket üretmedi ve değiştirmedi.

### 4.2 K1 ve R15

| Gereksinim | Tanım | Durum |
|---|---|---|
| **R15** | Puan–metin tutarsızlığının elle incelenmesi (kodlanmış örneklem) | **Karşılandı (A60 ile, sınırlılıklarla).** 60 kayıt kodlandı, puan–metin uyumu ölçüldü (§5). Kaydedilen sapmalar: tek değerlendirici, yapay zekâ danışmanlığı, örneklemin K1 kuyruğu değil A60 olması. Resmî rubrik belgesi bulunamadığı için hocanın tam ifadesi kontrol edilemedi. |
| **K1** (özgün kuyruk) | `start_insan_inceleme.bat`; G11 formundan **test** bölümündeki 60 hedefli kayıt (4 otomatik kategori × 15) | **Etiketlenmedi (0/60).** R15'in amacı A60 ile karşılandı; K1'in ayrı sorusu açık kalıyor: "test hataları etiket hatası mı?" Zorunlu değil, isteğe bağlı. A60 ile ortak kaydı yok. |

## 5. Sonuçlar

Tüm sayılar `reports/final_evidence/g81_insan_dogrulamasi.json` dosyasından gelir. Bütün karşılaştırmalarda bootstrap
GA'ları yıldıza göre tabakalıdır (2000 tekrar, tohum 42).

### 5.1 Yıldız etiketi ↔ insan dilsel duygu

**Karışıklık matrisi** (satır: insan, sütun: yıldız etiketi):

| İnsan \ Yıldız etiketi | Olumsuz | Nötr | Olumlu |
|---|---|---|---|
| **Olumsuz** (28) | 21 | 6 | 1 |
| **Nötr** (9) | 3 | 3 | 3 |
| **Olumlu** (23) | 0 | 3 | 20 |

**Sınıf metrikleri:**

| Sınıf | Precision | Recall | F1 | Ağırlıklı F1 |
|---|---|---|---|---|
| Olumsuz | 0,875 | 0,750 | 0,808 | 0,711 |
| Nötr | 0,250 | 0,333 | **0,286** | 0,253 |
| Olumlu | 0,833 | 0,870 | 0,851 | 0,971 |

**Toplam:** uyum 0,733 · κ 0,577 ("orta") · Macro-F1 0,648. Doğal yıldız payına göre ağırlıklı: uyum 0,919, κ 0,620,
Macro-F1 0,645. Ağırlıklı uyuşmazlık yaklaşık %8; bu değer 5★'ın baskınlığından gelir ve GA'sı geniştir.

**Yıldız başına uyum:**

| Yıldız | n | Uyum | Wilson %95 GA | İnsan dilsel dağılımı | Ort. memnuniyet |
|---|---|---|---|---|---|
| 1★ | 12 | 0,917 | [0,646; 0,985] | Olumsuz 11, Nötr 1 | 1,33 |
| 2★ | 12 | 0,833 | [0,552; 0,953] | Olumsuz 10, Nötr 2 | 1,64 |
| 3★ | 12 | **0,250** | [0,089; 0,532] | Olumsuz 6, Nötr 3, Olumlu 3 | 2,50 |
| 4★ | 12 | 0,667 | [0,391; 0,862] | Olumlu 8, Nötr 3, Olumsuz 1 | 3,67 |
| 5★ | 12 | 1,000 | [0,758; 1,000] | Olumlu 12 | 4,67 |

### 5.2 Modeller ↔ insan

**T02** (örneklem-içi):

| Sınıf | Precision | Recall | F1 |
|---|---|---|---|
| Olumsuz | 0,920 | 0,821 | 0,868 |
| Nötr | 0,417 | 0,556 | 0,476 |
| Olumlu | 0,913 | 0,913 | 0,913 |

**OOF TF-IDF+LR:**

| Sınıf | Precision | Recall | F1 |
|---|---|---|---|
| Olumsuz | 0,952 | 0,714 | 0,816 |
| Nötr | 0,571 | 0,444 | 0,500 |
| Olumlu | 0,719 | 1,000 | 0,836 |

**Karışıklık matrisleri** (satır: insan; sütunlar: Olumsuz / Nötr / Olumlu):

| İnsan sınıfı | T02 | OOF TF-IDF+LR |
|---|---|---|
| Olumsuz | 23 / 5 / 0 | 20 / 3 / 5 |
| Nötr | 2 / 5 / 2 | 1 / 4 / 4 |
| Olumlu | 0 / 2 / 21 | 0 / 0 / 23 |

**Bağlam için, referans yıldız etiketi olduğunda:**
- T02 ↔ yıldız: uyum 0,833, κ 0,740. Örneklem-içi.
- OOF LR ↔ yıldız: uyum 0,667, κ 0,465.
- Kaydı görmemiş model, **insanla yıldız etiketinden daha çok uyuşuyor** (0,783 ve 0,667).

**Model yıldız etiketinden ayrıldığında değerlendirici kimin yanında?**

| Model | Ayrılma sayısı | İnsan modelle aynı | İnsan yıldızla aynı | İnsan üçüncü sınıf |
|---|---|---|---|---|
| T02 (örneklem-içi) | 10 | 6 | 1 | 3 |
| OOF TF-IDF+LR | 20 | 10 | 7 | 3 |

### 5.3 Nötr uyuşmazlıkları

- **İnsanın Nötr dediği kayıtlar (9):**
  - Özgün yıldızları: 1★ 1 · 2★ 2 · 3★ 3 · 4★ 3 · 5★ 0.
  - Yani insan-Nötr kayıtların üçte ikisi 3★ dışından geliyor.
  - Bunların 6'sında (%67) "Karışık duygu" işaretli. İnsan için Nötr çoğunlukla "dengeli karışık" anlamına geliyor.
- **3★ kayıtlar (12):**
  - İnsan etiketi: 6 Olumsuz, 3 Nötr, 3 Olumlu.
  - Algılanan memnuniyet: 1 → 4 kayıt, 2 → 1, 3 → 4, 4 → 3.
  - Yani 3★'ların çoğu metinde tek yönlü bir duygu taşıyor.
  - Örnekler (başka sözcüklerle): fiyatına göre beklentinin altında kaldığını ve kumaşı hiç beğenmediğini söyleyen
    yorum (#1) ve ürünün iç gösterdiğinden yakınan kısa yorum (#45) 3★ ama açıkça olumsuz. Hediye aldığı ürünü
    "güzel" bulan yorum (#43) 3★ ama olumlu. Birebir metinler Git dışındaki örnek dosyasındadır (§5.7).
- **Model tahminleri:**
  - T02, insan-Nötr kayıtların 5/9'unu Nötr buldu.
  - OOF LR 4/9 buldu; 4'ünü Olumlu tahmin etti. Kısa ve olumlu sözcüklü karışık metinlerde Olumlu'ya kayıyor.
  - T02, 3★ kayıtların 8/12'sini Nötr tahmin ediyor. İnsan ise yalnızca 3'ünü Nötr buluyor.
  - T02 bu kayıtlarla eğitildiği için bu, yıldız etiketinin ezberlenmesiyle tutarlı. T02'nin 3★'da insanla uyumu yalnızca
    0,583; OOF LR'de 0,833.

### 5.4 İşaretler ve güven

| İşaret | k / 60 | Oran [Wilson %95] | Yıldızla uyuşmayan kayıtlarda |
|---|---|---|---|
| Karışık duygu | 10 | %16,7 [9,3; 28,0] | 5 |
| Belirsiz | 1 | %1,7 [0,3; 8,9] | 1 |
| Yetersiz bilgi | 0 | %0 [0; 6,0] | 0 |
| İroni | 1 | %1,7 [0,3; 8,9] | 0 |

**Güven dağılımı:** 5 → 30 kayıt, 4 → 24, 3 → 5, 2 → 1. Ortalama 4,38.

**Güven ve uyum:**

| Güven | Kayıt | Yıldızla uyum |
|---|---|---|
| 5 | 30 | %87 |
| 4 | 24 | %62 |
| 3 | 5 | %60 |
| 2 | 1 | %0 |

Uyuşmazlık kayıtlarında ortalama güven 4,0, uyumlu kayıtlarda 4,52. Değerlendirici, uyuşmazlıkların çoğunda da
emin (güven ≥ 4). Bu, uyuşmazlıkların büyük kısmının "belirsiz metin" değil, **metinle çelişen yıldız** olduğuna işaret
eder.

### 5.5 Uyuşmazlık nedenleri

16 uyuşmazlık, değerlendiricinin kendi işaretlerinden türetilen saydam bir kural tabanlı sınıflamayla gruplandı:

| Neden | Kayıt |
|---|---|
| 3★ ama metin tek yönlü olumsuz | 6 |
| Karışık duygu: baskın kutup ya da denge yıldız sınıfından farklı | 5 |
| 3★ ama metin tek yönlü olumlu | 3 |
| Kısa, bilgi veren metin; açık duygu yok | 1 |
| Belirsiz metin | 1 |

**Yorum.** Uyuşmazlıkların %56'sı (9/16) 3★ kayıtlardan geliyor. 4★ uyuşmazlıklarının hepsi çekinceli ya da karışık
metinler (ör. #51: ürünü güzel bulan ama vaat edilen etkiyi göremediğini söyleyen yorum). İroni ve yetersiz bilgi bu örneklemde neredeyse hiç
neden olmadı.

### 5.6 Algılanan memnuniyet ↔ özgün yıldız (n = 59)

**Uyum ölçüleri:**
- Spearman ρ = 0,833 (bootstrap GA [0,737; 0,900]).
- Karesel ağırlıklı κ = 0,824.
- Tam eşleşme %55,9; ±1 içinde %89,8.
- Ortalama mutlak fark 0,54.
- Ortalama fark (insan − yıldız) −0,24: Değerlendirici metinden, verilen yıldızdan biraz daha düşük memnuniyet okuyor.

**Dikkat çeken bulgular:**
- Memnuniyet sınıfı (1–2 / 3 / 4–5) ile yıldız etiketinin uyumu 0,763 (κ 0,625). Bu, dilsel duygu ile yıldız uyumundan
  (0,733) yalnızca biraz yüksek.
- Değerlendiricinin kendi dilsel duygu etiketi ile memnuniyet sınıfı %94,9 uyuşuyor (κ 0,917). Değerlendirici iki kavramı
  pratikte birlikte yargılamış.
- 3★ kayıtlarda memnuniyet 1–4 arasına dağılıyor. Yani uyumsuzluk "dil ile memnuniyet farklıdır" ayrımından çok,
  **yıldızın metinden okunabilen memnuniyeti yansıtmamasından** kaynaklanıyor.

### 5.7 Açıklayıcı örnekler

17 maskelenmiş örnek `reports/final_evidence/hata_analizi/g81_aciklayici_ornekler.md` dosyasındadır. Dosya gerçek yorum
metni içerdiği için Git dışında tutulur.

- **Maskelenenler:** @kullanıcı adı, URL, e-posta, telefon, beden/kilo ölçüsü, marka ve sağlık bilgisi. Ürün adı yazılmaz.
- **Kapsanan türler:**
  - 3★ ama olumsuz (#1, #42, #45);
  - 3★ ama olumlu (#43, #33);
  - gerçek Nötr (#5, #48);
  - 4★ çekinceli (#51, #57, #60, #11);
  - düşük yıldızlı karışık (#37, #21);
  - bilgi veren kısa metin (#30);
  - ironi (#53);
  - T02 hatası (#19);
  - iç tutarlılık uyarısı (#13).

## 6. Önceki bulguların sınanması

Etiketler sınırlı insan kanıtıdır: n = 60, tek değerlendirici, yapay zekâ danışmanlı. "Desteklendi", bu örneklemde
tutarlı kanıt bulundu anlamına gelir; kanıtlandı anlamına gelmez.

| Önceki bulgu (`bilimsel_bulgular_ve_sinirlamalar.md`) | G81 sonucu | Karar |
|---|---|---|
| B4: Yıldız etiketi metinle sık çelişir, en çok orta yıldızlarda | 3★ uyuşmazlığı %75, 4★ %33 | **Desteklendi** (3★ ve 4★ için) |
| B4 (ayrıntı): Confident Learning işaret sırası 2★ %42 > 3★ %33 | İnsan: 2★ %17, 3★ %75 | **Desteklenmedi.** Otomatik işaret 2★'ı abartıyor, 3★'ı küçümsüyor |
| B5 [hipotez]: Tavanın ana nedeni etiket tanımı (3★ "memnuniyet" ≠ "dilsel duygu") | 3★ metinlerin %75'i tek yönlü ya da karışık. Yıldız etiketinin Nötr F1'i insana göre 0,29. Ancak insan memnuniyeti de 3★ ile eşleşmiyor (memnuniyet sınıfı uyumu 0,763 ≈ dilsel 0,733) | **Kısmen desteklendi, yeniden ifade edilmeli.** Sorun yalnızca dil–memnuniyet kavram farkı değil: 3★ puanı, metinden okunabilen memnuniyeti zayıf yansıtıyor. Nötr sınıfı bu yüzden metinle zayıf tanımlanmış |
| Model hatalarının önemli kısmı etiket gürültüsüdür | OOF LR yıldızdan ayrıldığında insan 10/20 modelle, 7/20 yıldızla aynı. T02'de 6/10 – 1/10 (örneklem-içi) | **Desteklendi** (küçük n) |
| B3: Nötr F1 ≥ 0,80 hedefine mevcut hata profiliyle ulaşmak güçtür | Yıldız etiketinin kendisi insana göre Nötr F1 0,29 | **Bu veriyle sınanamaz** (G82'de düzeltildi). 60 kayıt matematiksel bir üst sınır kanıtlamaz. Ayrıca hedef metrik yıldız etiketine göre ölçülür; yıldız etiketinin insana göre aldığı F1 bu hedefi sınırlamaz. Bulgu yalnızca Nötr yıldız etiketinin bu örneklemde metinle zayıf örtüştüğünü gösterir |
| Nötr hatalarının ana kaynağı karışık/çekinceli yorumlar | İnsan-Nötr kayıtların %67'si karışık; 4★ uyuşmazlıklarının tamamı çekinceli | **Desteklendi** |
| İroni ve yetersiz bilgi önemli hata kaynaklarıdır | İroni 1/60, yetersiz bilgi 0/60 | **Desteklenmedi** (bu örneklemde nadir; üst GA %9) |
| B2: Nötr hataları modelden bağımsız (9 model ortak hata) | Doğrudan sınanmadı (A60 fit'ten; G72 validation'da) | **Sınanmadı** |

## 7. Sınırlılıklar

- **Küçük örneklem:** n = 60; yıldız başına 12. Yıldız başına Wilson GA'ları ±0,2–0,3 genişliğindedir. 60 kayıttan tüm
  veri setine **doğrudan genelleme yapılmaz**. Ağırlıklı değerler yaklaşık ve yüksek varyanslıdır.
- **Tek değerlendirici:** Değerlendiriciler arası uyum (κ) hesaplanamaz. Değerlendirici-içi tutarlılık da ölçülmedi.
  Bunun için A_temsili ya da ikinci bir değerlendirici gerekir.
- **Yapay zekâ danışmanlığı:** Etiketler tamamen bağımsız insan yargısı değildir. Hangi kayıtlarda danışıldığı
  bilinmediği için etkisi ayrıştırılamaz.
- **Değerlendirici proje sahibidir:** Hipotezleri bildiği için beklenti yanlılığı olabilir.
- **A60 fit bölümünden:** T02 karşılaştırması örneklem-içidir. Validation ve test hakkında doğrudan bilgi vermez.
- **Uyuşmazlık nedenleri kural tabanlıdır:** Değerlendiricinin kendi işaretlerinden türetildi; ayrı bir kodlama değildir.
- **Etiketler kullanılmadı:** Hiçbir etiket eğitime, değerlendirmeye ya da özgün veriye eklenmedi.

## 8. Model seçiminin geçerliliği

T02 **korunur.** Gerekçeler:

- G78'in terfi kuralı değişmedi. Hiçbir aday bootstrap+Holm ölçütünü geçmedi.
- G81 yeni bir model karşılaştırması sağlamıyor:
  - M9 gibi birleştiricilerin fit üzerinde tahmini yok.
  - T02'nin A60 başarımı örneklem-içi.
- İnsan etiketiyle T02 κ = 0,708, OOF LR κ = 0,648. Bu fark seçim kanıtı olarak kullanılamaz.

**Rapora yansıması:** Yıldız etiketine karşı ölçülen Nötr başarımının (test F1 0,362), metne göre okunan Nötr kavramını
zayıf temsil ettiği açıkça yazılmalıdır.

## 9. Nihai teknik kontrol (G00–G81)

| Denetim | Sonuç |
|---|---|
| Korunan artefaktlar | G80 kaydına göre **16/16 SHA-256 eşleşiyor**: T02'nin 9 dosyası, ham CSV, işlenmiş CSV, veritabanı, test değerlendirmesi, model kaydı, G37/G57 zip'leri |
| Bütünlük denetimi (`g70_butunluk.py`) | 14/14 geçti |
| Test bölümü | G81'de yüklenmedi; yeni test değerlendirmesi yok |
| Model eğitimi | Yok. T02 yalnızca 60 metinde çıkarım yaptı |
| Etiketlerin eğitime eklenmesi | Yok |
| Otomatik testler | **421 geçti**, 0 başarısız (§12) |
| Deney envanteri | 213 gerçek deney (değişmedi) + G81 satırı (sayılmaz) |
| Başlatıcı düzeltmesi | `start_veri_odakli_etiketleme.bat` çalışma kopyası LF satır sonu yüzünden çalışmıyordu; CRLF'ye çevrildi. Git içeriği aynı |

### 9.1 Teslimat kontrolü (G00–G81)

| Alan | Durum | Kanıt |
|---|---|---|
| Veri, ETL, BSG, SQL | Tamam (G80'de yeniden üretildi, 5/5 SQL eşleşti) | `etl/g41_etl_yeniden_uretim.json`, `sql/final/` |
| EDA ve ön işleme | Tamam | `reports/figures/eda/`, `g43_on_isleme_ornekleri.md` |
| Modeller ve deneyler | Tamam (213 gerçek deney) | `tum_deneyler_envanteri.csv` |
| Değerlendirme ve hata analizi | Tamam; insan doğrulaması eklendi | `nihai_sinif_metrikleri.csv`, `g81_*` |
| Uygulama | Tamam (G80 tarayıcı kabulü) | `uygulama/g80_tarayici_kabul.json` |
| R15 elle inceleme | **Karşılandı (A60; sınırlılıklarla)** | Bu belge §4 |
| K1 hedefli test kuyruğu | Etiketlenmedi (isteğe bağlı) | §4.2 |
| Veri lisansı | **Doğrulanmadı** | `veri/g40_veri_kaynagi_lisans_etik.md` |
| Resmî rubrik | **Bulunamadı** | `akademik_kanit_haritasi.md` |
| Kod lisansı | Seçilmedi | README |
| Final rapor ve sunum | Hazırlanmadı (sonraki aşama) | — |

## 10. Kalan eksikler ve proje sahibinin işleri

1. **Lisans:** Kaggle veri seti lisansını kaynak sayfada doğrula. Kod lisansını seç.
2. **Rubrik:** Resmî rubrik belgesini proje klasörüne ekle.
3. **Yapay zekâ kullanım beyanı:** İnsan doğrulamasında ChatGPT danışmanlığı yapıldığını ekle. README'ye eklendi;
   final raporda da yer almalı.
4. **İsteğe bağlı:**
   - A_temsili'nin kalan 90 kaydı (≈ 50 dk): GA'yı daraltır, A60 ile değerlendirici-içi tutarlılığı ölçer.
   - İkinci bir değerlendirici: Cohen κ.
   - K1 test kuyruğu: test hataları etiket hatası mı?
5. **Final rapor ve sunum:** Word/PDF/PPT henüz oluşturulmadı. Bir sonraki aşamada birlikte hazırlanacak.

## 11. Dosyalar

| Dosya | İçerik | Git |
|---|---|---|
| `scripts/g81_etiketleme_analizi.py` | Analiz betiği | evet |
| `tests/test_g81.py` | 6 regresyon testi (sentetik veri) | evet |
| `reports/final_evidence/g81_insan_dogrulamasi.json` | Tüm toplu sonuçlar | evet |
| `reports/final_evidence/g81_uyum_ozeti.csv` | Karşılaştırma başına uyum, κ, Macro-F1 ve GA | evet |
| `reports/final_evidence/g81_sinif_metrikleri.csv` | Sınıf P/R/F1 (ham ve ağırlıklı) | evet |
| `reports/final_evidence/g81_karisiklik_matrisleri.csv` | Karışıklık matrisleri | evet |
| `reports/figures/final_g81/*.png` | 6 Türkçe grafik (300 dpi) | evet |
| `reports/final_evidence/hata_analizi/g81_aciklayici_ornekler.md` | 17 maskelenmiş örnek | **hayır** (yorum metni) |
| `reports/manual_review/g81_kayit_duzeyi.csv` | Kayıt düzeyi birleşik tablo | **hayır** |
| `reports/manual_review/g64_etiketler_A60_oncelikli_inceleyen1.csv` | Etiketler (değiştirilmedi) | **hayır** |

**Grafikler:**
- `karisiklik_matrisleri_insan.png`
- `yildiz_basina_uyusmazlik.png` (insan ile Confident Learning karşılaştırması)
- `memnuniyet_yildiz_iliskisi.png`
- `notr_ayrintisi.png`
- `isaretler_ve_guven.png`
- `uyum_ve_kappa.png`

**Yeniden üretim:**

```powershell
.\.venv\Scripts\python.exe scripts\g81_etiketleme_analizi.py   # ≈ 1 dk; T02 çıkarımı CPU
.\.venv\Scripts\python.exe scripts\g76_insan_analizi.py analiz
```

## 12. Otomatik test sonucu

`pytest` (tam paket, 14 Aralık 2026): **421 geçti**, 0 başarısız, 3 uyarı (üçüncü taraf kütüphane uyarıları). Önceki 415 test + 6 yeni G81 testi.
Korunan artefaktlar: 16/16 SHA-256 eşleşmesi; `g70_butunluk.py` 14/14.
