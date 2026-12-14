# G56 — Eğitim Sistemi Denetimi, Kök Neden Analizi ve Önceliklendirilmiş Çözüm Raporu

**Kapsam:** Notebook 03, 05 ve 06 eğitim kodu; kayıtlı modeller (G092-T01/T02, G21-R43/R44/MT); yerelde bulunan Colab
sonuç arşivleri; dağıtımdaki T02'nin dondurulmuş temsilleri.

**Ne yapılmadı:** Hiçbir model eğitilmedi, hiçbir ağırlık değiştirilmedi. Veri seti, özgün etiketler ve test bölümü
okunmadı/değiştirilmedi. Web uygulamasına ve Colab oturumuna dokunulmadı. Yalnızca çıkarım (T02 temsil çıkarımı, CPU)
ve saniyeler süren doğrusal başlık / kNN uydurmaları yapıldı. Tüm seçimler **dev** üzerinde, ölçüm **validation**
üzerinde bir kez yapıldı. Validation daha önce model seçiminde kullanıldığı için buradaki sayılar **geliştirme
sonucudur**; bağımsız başarım iddiası değildir.

**Kanıt dosyaları:**

- `reports/metrics/g56_egitim_denetimi.json` ← `scripts/g56_egitim_denetimi.py`
- `reports/metrics/g56_temsil_analizi.json` ← `scripts/g56_temsil_cikarimi.py` + `scripts/g56_temsil_analizi.py`
- Önceki tanılar: `reports/metrics/g32_tani.json`, `g30_celiskili_kayitlar.json`, `g19_etiket_kalitesi.json`

**Bulgu sınıfları:**

| Etiket | Anlamı |
|---|---|
| **[DH]** Doğrulanmış hata | Kodda/belgede gerçek bir yanlışlık; yeniden üretildi veya kaynağıyla gösterildi |
| **[ÖP]** Ölçülmüş problem | Kod doğru, ama ölçümle gösterilmiş bir başarım/tasarım sorunu |
| **[SH]** Sınanmamış hipotez | Gerekçeli ama henüz ölçülmemiş; garanti değildir |

---

## 0. Yönetici özeti

### Eğitim kodunda başarımı düşüren hata bulunamadı

Sınıf ağırlıkları, kayıp indirgeme, örnekleme planları, ısınma ve LR hesabı üç defterde de doğru uygulanıyor (§3, §5).

**`lr_scheduler.step() before optimizer.step()` uyarısı:**

- **Nedeni:** fp16 GradScaler'ın ilk adım(lar)da taşma nedeniyle `optimizer.step()`'i atlaması [DH; CPU'da birebir
  yeniden üretildi].
- **Etkisi:** ihmal edilebilir. 20 atlamada bile LR kütlesinin %99,98'i korunuyor.
- **Ne zaman görülür:** yalnızca T4/fp16'da; bf16'da oluşmaz.

### Bulunan gerçek hatalar başarımla ilgili değil

- [DH] G35 (notebook 05) Colab koşusunda 3 deneyin 2'si `RecursionError` ile çöktü. G38'de düzeltilmişti.
- [DH] `grad_accum` notebook 05'te etkin partiyi büyütüyor, 06'da bölüyor; aynı ad iki farklı anlam taşıyor.
- [DH] T01'in validation Macro-F1'i iki envanter belgesinde 0,671 yazıyor. Doğrusu **0,651**.
- [DH] Olumsuz/nötr emojilerin çoğu BERTurk sözlüğünde [UNK] (253 emojinin 190'ı). Etkilenen kayıt payı küçük
  (Olumsuz %2,4, Nötr %1,3).

### "Saatlerce farklı deney" yerelde kanıtlanmıyor

0,67–0,69 bandının tamamı aynı tarifin tekrarlarından geliyor (T02, iki tohum, çok görevli, tohum topluluğu). Notebook 05
gerçek ölçekte hiç koşmadı. Notebook 06'nın gerçek sonuçları henüz bu bilgisayarda yok (§1).

### Kök neden (ölçülmüş): darboğaz temsil ve etiket tanımı

Sorun optimizasyon, eşik ya da sınıflandırıcı başlığı değil:

- **Model öğreniyor, ama öğrenilebilir olan bitmiş.** fit Macro-F1 0,835. Dev F1 yarım epokta 0,672'ye ulaşıyor ve
  orada kalıyor.
- **Karar eşiği doymuş.** Oracle üst sınır +0,004.
- **Başlık doymuş.** Dondurulmuş T02 temsili üzerinde 9 farklı başlık / yeniden dengeleme / uzman / kNN yöntemi
  T02'yi geçemedi (0,628–0,694).
- **3★ ayrı bir küme değil.** 2★ ile 4★ arasında bir geçiş bölgesi:
  - Nötr siluet −0,20.
  - Nötr komşularının %53'ü Olumlu.
  - Yanlış Nötr tahminlerinin 268'i 4★, 108'i 2★ kayıtlardan geliyor.
- **Bağımsız destek.** Trendyol yorumlarıyla yapılan en yakın çalışma da BERTurk ile Macro-F1 0,67 bildiriyor (§11).

### Değerlendirme protokolünde ölçülmüş zayıflık

- Dev'de Macro-F1 standart hatası 0,011, eşleştirilmiş fark SH'si ≈0,007.
- Pilot ve kontrol noktası sıralaması **ham argmax** ile yapılıyor. Örnekleme ve kayıp deneylerini karar eşiği kayması
  yüzünden haksız değerlendirebilir: T01'de yalnızca ofsetle +0,022.

### Öncelikli çözümler (§14)

0. **Ön koşul:** G37 sonuçları yerele alınırken ofset-adil, gürültü eşikli sıralama (eğitim gerekmez).
1. Farklı ön eğitimli kodlayıcılardan dev'de ağırlıklandırılmış topluluk.
2. Belirsizliği hedefe yansıtan yumuşak / sıralı etiket eğitimi (sert CE5 değil).
3. Görev uyarlamalı ön eğitim (TAPT) + emoji sözlük genişletmesi.

Hiçbiri ölçülmedi; hiçbir kazanç garanti edilmez.

---

## 1. Başlangıç düzeltmesi: "saatlerce Colab deneyi" gerçekte neyi kapsıyor?

**[ÖP]** Bilgisayarda bulunan tüm eğitim kanıtı tarandı (`artifacts/`, `.tmp/`, `D:\` kökündeki sonuç ZIP'leri):

| Kaynak | Ne | Gerçek eğitim mi? | Sonuç |
|---|---|---|---|
| Notebook 03 (G092) | T01 ağırlıksız CE, T02 ağırlıklı CE | Evet, tam veri, GPU | T01 **296 sn**, T02 **589 sn** eğitim |
| G21 (yerel CPU) | T02 tarifi tohum 43/44 + çok görevli (MT) | Evet, tam veri | val 0,6918 / 0,6838 / 0,6950 |
| `D:\sentimenttr_g35_sonuclar_20261213_0910.zip` (notebook 05) | SMOKE_TEST, 3 deney | Hayır (fit'in %2'si, 1 epok) | **3 deneyin 2'si çöktü** (A01, G01: `RecursionError`), F01 çoğunluk sınıfı |
| `D:\g37_sonuclar_SMOKE_TEST_20261213_1035.zip` (notebook 06) | SMOKE_TEST, 10 deney | Hayır (1.339 kayıt, 42 adım) | Hepsi ≈ çoğunluk sınıfı (0,315); boru hattı çalışıyor |
| Etkin G37 Colab oturumu | QUICK/STANDARD araştırma (varsayım) | Bilinmiyor | **Sonuçları bu bilgisayarda yok**; incelenemedi |

**Sonuç:** 0,67–0,69 bandını üreten modellerin tamamı **aynı tarifin** (BERTurk cased + küçük harfli metin + ağırlıklı
CE + 3 epok) tekrarlarıdır: T02, R43, R44, MT ve 3 tohumlu topluluk. Notebook 05 hiçbir zaman gerçek ölçekte çalışmadı
(çöken paket G38'de düzeltildi). Notebook 06'nın gerçek sonuçları henüz yerelde değil. Yani "farklı yöntemler denendi ve
hepsi 0,69'da kaldı" sonucu **mevcut kanıtla desteklenmiyor**; desteklenen şey "aynı tarif, tohum ve başlık
değişiklikleriyle 0,684–0,695 aralığında kalıyor" ifadesidir.

**[DH] Belge hatası:** `docs/g34_deney_envanteri.md` ve `docs/g37_deney_envanteri.md`, T01'in validation Macro-F1'ini
**0,671** olarak veriyor. Kayıtlı logitlerden ve `T01/metrics.json`'dan doğrulanan değer **0,6513**'tür.

---

## 2. Notebook 03, 05 ve 06 eğitim kodu karşılaştırması

03 eğitimi defterin içinde (satır içi döngü); 05 `research/runner.py::train_one`; 06 `lab/trainer.py::train_run`
kullanır. Satır satır karşılaştırmanın özeti:

| Konu | 03 (T01/T02, dağıtımdaki) | 05 (G35 runner) | 06 (G37 lab trainer) | Değerlendirme |
|---|---|---|---|---|
| Girdi | `text` (küçük harf + maske) | `text` | `text_view` (A00 küçük harf, P01 özgün harf) | 06'da harf ablasyonu var |
| max_len | fit p99'dan → 72 | yapılandırma | 72 | Aynı |
| Model başlığı | `BertForSequenceClassification` (pooler → dropout → doğrusal) | özel `build` | `pooler` → dropout → doğrusal | Eşdeğer mimari |
| Sınıf ağırlığı | `(n/(3·n_c))^0,5` → [2,450; 2,621; 0,610] | `losses.power_weights` | `objectives.class_weights("power")` | **Birebir aynı** (bkz. §5) |
| Kayıp indirgeme | `CrossEntropyLoss(weight)` (Σw·l / Σw) | aynı | `weighted_reduce` (Σw·l / Σw) | Sayısal eşit (fark < 1e-6) |
| Kayıp hassasiyeti | `logits.float()` | `_up` (**G35'te sonsuz özyineleme**) | `_up` (düzeltilmiş) | 05 paketi G38'de yeniden üretildi |
| Parti | uzunluk kovası (B·50 parça), tek RNG akışı | epok başına `rng([seed, epok])` | `rng([seed, epok, 104729])` | Farklı karıştırma → tohum 42 bile birebir T02'yi üretmez |
| Pilot alt kümesi | — | `pilot_subset(seed=cfg.seed)` → **tohuma bağlı** | `seed=42` sabit | 05'te tohum karşılaştırmaları farklı veride |
| Gradyan biriktirme | yok | `batch_size` mikro-parti, **etkin parti = B × accum** | mikro = B / accum, **etkin parti = B** | **[DH] Aynı adlı parametre iki defterde zıt anlamda** |
| Adım sayısı | `ceil(N/B) × 3` | ilk epok planının boyundan | `ceil(epochs · ceil(N/B))`, plan epokları adım dolana dek | 05'te değişken boylu örnekleme planlarında zamanlayıcı ufku kayabilir |
| Hassasiyet | her zaman fp16 + GradScaler | Ampere+ bf16, değilse fp16 | aynı | Uyarı yalnızca fp16 yolunda (bkz. §3) |
| Zamanlayıcı | doğrusal, %6 ısınma | doğrusal/kosinüs | doğrusal/kosinüs | Aynı |
| Kırpma | tüm parametreler, 1,0 | tüm parametreler | `requires_grad` olanlar | Eşdeğer |
| Değerlendirme | epokta 2, sabır 2 | yapılandırma | epokta 2, sabır 2 | Sabır = 1 epok iyileşmeme |
| Kontrol noktası seçimi | dev **ham argmax** Macro-F1 | aynı | aynı | **[ÖP]** bkz. §8 |

**[DH] `grad_accum` anlam çelişkisi.** 05'te `GENEL_DEGISIKLIK = {"batch_size": 16, "grad_accum": 2}` etkin partiyi 32
yapar (16×2). 06'da aynı ayar etkin partiyi 16 bırakır ve onu 8'lik iki mikro-partiye böler. 06'nın OOM kurtarması
(`grad_accum *= 2`) kendi anlamıyla tutarlıdır; ancak iki defter arasında ayar taşıyan biri farklı bir deney koşturur.
Etkisi şu ana kadar sıfırdır (05 gerçek ölçekte hiç koşmadı), yine de belgelenmeli.

---

## 3. `lr_scheduler.step() before optimizer.step()` uyarısının gerçek nedeni

**[DH — mekanizma doğrulandı, etkisi ölçüldü: ihmal edilebilir]**

**Neden:** fp16 karma hassasiyette `torch.amp.GradScaler` kayıp ölçeğiyle (başlangıç 2¹⁶ = 65.536) başlar. İlk adım(lar)da
ölçekli gradyanlar fp16 aralığını aşar → `scaler.step(optimizer)` inf/NaN bulur ve **`optimizer.step()`'i atlar**,
ölçeği yarıya indirir. Üç defterin de döngüsü ardından koşulsuz `scheduler.step()` çağırır. PyTorch, optimizer hiç adım
atmadan zamanlayıcı ilerletildiğini algılayıp uyarıyı **bir kez** basar.

**Yeniden üretim (CPU, `scripts/g56_egitim_denetimi.py::scheduler_warning_demo`):** 4 adımlık döngüde ilk adımda taşma
zorlandı. Sonuç: adım 0'da `optimizer_step_atlandi = True`, ölçek 65.536 → 32.768, LR yine de 0 → 6,7e-6'ya ilerledi ve
birebir şu uyarı yakalandı: *"Detected call of `lr_scheduler.step()` before `optimizer.step()`…"*. Sonraki adımlar normal.

**Neden olmayanlar (denetlendi):**

- Gradyan biriktirme: 05'te `scheduler.step()` yalnızca gerçek optimizer adımından sonra; 06'da her parti bir optimizer
  adımı. Sıra doğru.
- Isınma/LR hesabı: `get_linear_schedule_with_warmup(opt, int(0,06·T), T)`; T, gerçekleşen optimizer adımlarıyla aynı
  sayıda `scheduler.step()` çağrısıyla tüketiliyor.
- 06'daki `head_warmup_steps` (LP-FT) yalnızca kodlayıcı gradyanlarını siler; uyarıyla ilgisi yok.
- bf16 (L4/A100): GradScaler kapalı → uyarı **oluşmaz**. Uyarı yalnızca T4 (fp16) yolunda görülür.

**Etkisi:** k atlanan adım, LR eğrisini k adım öne kaydırır ve k güncelleme kaybettirir. T02 bütçesinde (6.279 adım,
376 ısınma adımı) 20 atlamada bile toplam LR kütlesi %99,98'de kalıyor; kayıp güncelleme payı %0,32. BERT ince
ayarında tipik atlama sayısı birkaç adımdır (bu çalışmada GPU olmadığı için **sayı ölçülmedi**). **Sonuç: uyarı
başarım darboğazının nedeni değildir.**

**Önerilen düzeltme (isteğe bağlı, davranışı değiştirmez):** `scale_before = scaler.get_scale(); scaler.step(opt);
scaler.update(); if scaler.get_scale() >= scale_before: scheduler.step()` biçimi atlanan adımda zamanlayıcıyı da bekletir
ve atlama sayısını kaydetmeye olanak verir. Etkin G37 paketi değiştirilmemelidir; bir sonraki paket sürümüne bırakılmalı.

---

## 4. Model gerçekte kaç örnek gördü? Adımlar, epoklar, erken durdurma

Değerler `trainer.train_run` ile aynı adım mantığını izleyen bir benzetimle hesaplandı (gerçek plan üreticisi
`balancing.plan_epoch` kullanıldı; tohum 42).

**Tamamlanmış gerçek eğitimler:**

| Koşu | fit kaydı | Adım/epok | Gerçekleşen adım | Seçilen adım (epok) | Erken durdu mu? |
|---|---:|---:|---:|---|---|
| T02 | 66.968 | 2.093 | 6.279 (3,0 epok) | 6.276 (3,0) | Hayır |
| T01 | 66.968 | 2.093 | 3.138 (1,5 epok) | **1.046 (0,5)** | **Evet** |

**[ÖP] T01 ↔ T02 karşılaştırması karışık (confounded).** T01'in seçilen kontrol noktası yalnızca **yarım epok**
eğitilmiş ve LR'si henüz tepedeyken alınmış; ardından iki gürültülü değerlendirmede iyileşmeyince durmuş. "Sınıf
ağırlığı +0,041 kazandırdı" sonucu ağırlığın, karar eşiğinin ve erken durdurmanın birleşik etkisidir (ayrıştırma §8'de).

**G37 aşamaları (her deney için ortak):**

| Aşama | fit kaydı | Adım | Değerlendirme aralığı / sayısı | Sabır (epok karşılığı) | Isınma adımı |
|---|---:|---:|---|---|---:|
| Pilot (%35, 2 epok) | 23.438 (Olumsuz 1.301 · Nötr 1.137 · Olumlu 21.000) | 1.466 | 366 adım / 5 | 1,0 | 87 |
| Tam (3 epok) | 66.968 | 6.279 | 1.046 adım / 7 | 1,0 | 376 |

**Benzersiz örnek ve tekrar (seçilmiş deneyler):**

| Deney | Aşama | Görülen benzersiz | Nötr benzersiz / gösterim (ort. tekrar) | Olumlu benzersiz |
|---|---|---:|---|---:|
| A00 (özgün dağılım) | pilot | 23.438 | 1.137 / 2.274 (2,0) | 21.000 |
| A00 | tam | 66.968 | 3.249 / 9.747 (3,0) | 60.001 |
| B01 hibrit 70/15/15 | tam | 66.321 | 3.249 / 30.135 (9,3) | 59.354 |
| B02 hibrit 60/20/20 | tam | 64.816 | 3.249 / 40.182 (**12,4**) | 57.849 |
| B04 tam denge | tam | 52.009 | 3.249 / 66.969 (**20,6**) | 45.042 |
| B05 sınıf-farkında 60/20/20 | tam | 65.350 | 3.249 / 37.674 (11,6) | 58.383 |
| B07 dönen alt örnekleme | tam | 60.161 | 3.249 / 40.178 (12,4) | 53.194 |

**Okuma:**

- Hiçbir yöntem yeni Nötr bilgisi eklemiyor: Nötr'ün **benzersiz** içeriği her zaman 3.249 kayıttır (pilotta 1.137).
  Dengeleme yalnızca aynı kayıtların tekrar sayısını artırır: 60/20/20'de her Nötr kaydı ortalama **12 kez**, tam
  dengede **21 kez** görülür. T02'nin fit Nötr'ünü zaten 3 tekrarda ezberlediği düşünülürse (bkz. §7), daha fazla tekrar
  ezberi artırır.
- Pilot aşamasında Nötr için yalnızca **1.137 benzersiz kayıt** vardır. Pilotlar bu yüzden Nötr açısından tam
  eğitimden çok daha gürültülüdür.
- Erken durdurmanın sabrı her aşamada **1 epok** iyileşmemeye karşılık gelir. Dev'de Macro-F1'in standart hatası 0,011
  olduğundan (bkz. §8) sabır kararları kısmen gürültüye bağlıdır; T01'in yarım epokta kalması bunun örneğidir.

---

## 5. Sınıf ağırlıkları, örnekleme ve kayıp gerçekten uygulanıyor mu?

**[Doğrulandı — hata yok]**

| Denetim | Sonuç |
|---|---|
| G37 A00 ağırlıkları = T02 eğitim ağırlıkları | [2,450295; 2,621188; 0,609949] — **birebir eşit** |
| `objectives.weighted_reduce` = `torch.nn.functional.cross_entropy(weight=…)` | 1,360877 = 1,360877 |
| 05 `weighted_ce` (G38 düzeltmesi sonrası), fp16 girdi | fark 1e-5 (yalnızca fp16 yuvarlama) |
| DRW (`drw_start = None`) | ağırlık her adımda etkin |
| Örnekleme planları | `plan_statistics` hedef dağılımı tutturuyor (ör. B02: etkin 0,20 / 0,20 / 0,60) |
| Dev / validation / test dengelenmiyor mu? | Evet, yalnızca fit planlanıyor |

**Kayıp kütlesinin sınıflara dağılımı** (fit sayıları × ağırlık):

| | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Ağırlıksız | %5,6 | %4,9 | %89,6 |
| T02 (p = 0,5) | %16,8 | %15,7 | %67,5 |

T02 tahmin dağılımı (895 / 957 / 14.097) gerçek dağılıma (887 / 774 / 14.288) yakın. Model çoğunluğa yığılmıyor;
ağırlık amacına ulaşmış.

---

## 6. Nötr sınıfın derin analizi (T02, validation)

**Karışıklık matrisi** (satır = gerçek, sütun = tahmin):

| | Olumsuz | Nötr | Olumlu | Duyarlılık |
|---|---:|---:|---:|---:|
| Olumsuz (887) | 641 | 171 | 75 | 0,723 |
| Nötr (774) | 134 | **338** | 302 | **0,437** |
| Olumlu (14.288) | 120 | 448 | 13.720 | 0,960 |
| Kesinlik | 0,716 | **0,353** | 0,973 | |

**[ÖP] Yıldız düzeyinde ayrıştırma — sorunun asıl biçimi:**

| Gerçek yıldız | Kayıt | Tahmin Olumsuz | Tahmin Nötr | Tahmin Olumlu | Ortalama P(Nötr) |
|---|---:|---:|---:|---:|---:|
| 1★ | 582 | %81,3 | %10,8 | %7,9 | 0,117 |
| 2★ | 305 | %55,1 | **%35,4** | %9,5 | **0,312** |
| 3★ | 774 | %17,3 | %43,7 | %39,0 | **0,395** |
| 4★ | 1.805 | %2,1 | **%14,8** | %83,1 | 0,169 |
| 5★ | 12.483 | %0,7 | %1,4 | %97,9 | 0,032 |

- Yanlış Nötr tahminlerinin (619) kaynağı: **4★ 268**, 5★ 180, **2★ 108**, 1★ 63.
- Modelin Nötr olasılığı yıldızla **sıralı** artıp azalıyor; ancak 2★ (0,31) ile 3★ (0,40) neredeyse ayırt edilemiyor,
  4★'ın yaklaşık %15'i de Nötr'e kayıyor. Sorun "Nötr'ü tanımamak" değil; **komşu yıldızların (2★↔3★↔4★) metinden
  ayrılamaması**. 3 sınıflı eşleme bu sınırları tam bu belirsiz bölgeye koyuyor.
- Taban oranı etkisi: 4★ (1.805) ve 5★ (12.483) kayıtları Nötr'ün (774) 18 katı. Bu kütlenin %2–15'i bile Nötr
  kesinliğini ≈0,35'e bastırır.

**[ÖP] Karar eşiği ile çözülemiyor.** Yalnızca Nötr ofseti değiştirilerek validation üzerinde *en iyi* (oracle, seçimde
kullanılamaz) Nötr F1 **0,399**'dur (P 0,324 / R 0,521); şu anki 0,391'den yalnızca +0,008 fazla. Üç sınıf ofsetiyle
oracle Macro-F1 0,6963 (şu an 0,6922). **Karar kuralının tavanı ≈ +0,004 Macro-F1'dir.**

**Eğitim kaybı ve temsil:** bkz. §7 (fit üzerinde ezber) ve §9 (temsil ayrışması).

---

## 7. Underfitting, overfitting ve etiket belirsizliğinin ayrıştırılması

T02 tüm fit kümesi (66.968 kayıt) üzerinde yeniden çalıştırıldı (yalnız çıkarım). Önceki raporlar yalnızca 5.000'lik
izleme örneklemini kullanıyordu.

| Küme | Macro-F1 | Olumsuz F1 | Nötr F1 | Olumlu F1 |
|---|---:|---:|---:|---:|
| fit (eğitildiği kayıtlar) | 0,835 | 0,884 | **0,641** | 0,980 |
| dev (görülmemiş, grup-ayrık) | 0,694 | 0,735 | 0,379 | 0,968 |
| validation | 0,692 | 0,719 | 0,390 | 0,967 |

**[ÖP] Underfitting değil.** Olumlu ve Olumsuz fit'te neredeyse tam öğrenilmiş. Daha uzun eğitim gerekmiyor: dev
Macro-F1 **yarım epokta zaten 0,672**, üç epok boyunca 0,672–0,694 bandında yatay. Model genelleme düzeyine ilk yarım
epokta ulaşıyor. Sonraki adımlar yalnızca fit'i ezberletiyor: izleme F1 0,70 → 0,84, dev kaybı 2. epoktan sonra
yükseliyor. E07 (4 epok + kosinüs) için beklenti bu yüzden düşüktür [SH].

**[ÖP] Overfitting var ama sorunun kaynağı değil, sonucu.** fit–dev açığı 0,14 Macro-F1. Nötr'de açık daha büyük
(0,64 → 0,38). Erken durdurma en iyi dev noktasını zaten seçiyor. Ezber, öğrenilebilir bir genellemenin yerine geçmiyor;
**öğrenilebilir genelleme zaten tükenmiş**.

**[ÖP] Eğitim verisinde bile Nötr ayrışmıyor.** Model kendi eğitim kayıtlarında bile Nötr'ü yalnızca 0,64 F1 ile
ayırabiliyor. T02 temsil uzayında Nötr'ün siluet katsayısı fit'te **0,10**, validation'da **−0,20** (Olumsuz 0,30,
Olumlu 0,69). Negatif siluet, ortalama bir Nötr kaydının başka bir sınıfa kendi sınıfından daha yakın olduğu anlamına
gelir.

**[ÖP] Etiket belirsizliği baskın etken.** Kanıtlar:

1. **Yıldız sürekliliği.** Validation temsil merkezleri arasındaki kosinüs: 1★–2★ **0,92**, 2★–3★ 0,75, 3★–4★ **0,85**,
   4★–5★ **0,96**, 2★–4★ 0,36. 3★ ayrı bir küme değil, 2★ ile 4★ arasındaki **bir geçiş bölgesi**. 3 sınıflı eşleme
   sınırları tam bu geçişe koyuyor.
2. **Komşuluk.** Validation Nötr kayıtlarının fit'teki en yakın 32 komşusunun ortalama dağılımı: Olumlu **%53**, Nötr %31,
   Olumsuz %16. Olumsuz kayıtların komşularının %66'sı Olumsuz, Olumlu'nun %96'sı Olumlu.
3. **Birebir aynı metin çelişkisi** (G30). Validation Nötr duyarlılığının metin-yalnız tavanı 0,908. Bu yalnızca birebir
   tekrarları kapsar; anlamca eş ifadelerdeki çelişki daha büyüktür.
4. **Confident Learning** (G19). Şüpheli payı Nötr'de %24,5, 2★'da %33,6, 4★'da %28,7.

**Ayrıştırma sonucu:**

| Etken | Durum | Macro-F1'e etkisi |
|---|---|---|
| Underfitting | Yok | — |
| Optimizasyon hatası (zamanlayıcı, ağırlık, kayıp, örnekleme) | Yok (§3, §5) | ≈0 |
| Karar eşiği | Doymuş | ≤ +0,004 (oracle) |
| Sınıflandırıcı başlığı | Doymuş | ≤ 0 (bkz. §9) |
| Overfitting / ezber | Var | Erken durdurma ile sınırlanmış; sonuç, neden değil |
| **Komşu yıldızlar arası metin belirsizliği (etiket tanımı + gürültü)** | **Baskın** | Asıl tavan |

---

## 8. Değerlendirme ve seçim tasarımındaki ölçülmüş problemler

**[ÖP] 1. Dev kümesi küçük farkları ayırt edemiyor.** Grup bootstrap (2.000 tekrar, aynı metin grubu birlikte):

| Model | dev Macro-F1 | Standart hata | %95 GA | Nötr F1 SH |
|---|---:|---:|---|---:|
| T02 | 0,6936 | 0,0109 | 0,673–0,715 | 0,024 |
| G21-R43 | 0,7024 | 0,0104 | 0,682–0,723 | 0,023 |
| 3 tohum topluluğu | 0,7058 | 0,0107 | 0,686–0,727 | 0,024 |

Eşleştirilmiş fark (aynı bootstrap örnekleri): R43 − T02 = +0,009 ± 0,007 (sıralama bootstrap'in %11'inde tersine
dönüyor); R44 − T02 = +0,006 ± 0,008 (%24); MT − T02 = +0,006 ± 0,007 (%17). **Dev'de ≈0,015'ten küçük farklar
gürültüdür.** Pilot aşamasında 25–54 aday aynı dev ile sıralanıyor: bu, gürültüden kazanan seçme (kazananın laneti)
riskidir.

**[ÖP] 2. Kazananın laneti zaten görünüyor.** Kontrol noktası dev'de seçildiği için dev skoru iyimser: dev − val farkı
R43 **+0,011**, R44 **+0,016**, MT +0,005, T02 +0,002. 3 tohumlu topluluk dev'de +0,012 (GA 0'ı dışlıyor) kazanç
gösterirken validation'da yalnızca +0,003 kazandı.

**[ÖP] 3. Ham argmax sıralaması karar eşiğini temsil kalitesiyle karıştırıyor.** Dev'de uydurulan sınıf ofsetleri
validation'a uygulandığında:

| Model | val ham | val (dev ofsetli) | Kazanç | Oracle üst sınır |
|---|---:|---:|---:|---:|
| **T01** (ağırlıksız) | 0,6513 | **0,6736** | **+0,022** | 0,6784 |
| T02 | 0,6922 | 0,6938 | +0,002 | 0,6963 |
| R43 | 0,6918 | 0,6956 | +0,004 | 0,6964 |
| R44 | 0,6838 | 0,6881 | +0,004 | 0,6906 |
| MT | 0,6950 | 0,6850 | −0,010 | 0,6994 |

- T01 → T02 farkının (0,041) **yarısından fazlası (0,022) yalnızca karar eşiği**; kalanı (≈0,019) ağırlık + T01'in
  yarım epokta durması.
- Pilot sıralaması (`registry.rank_pilots`), kontrol noktası seçimi ve erken durdurma **ham argmax dev Macro-F1**
  kullanıyor. Önsel değiştiren deneyler (B ailesi örnekleme, C02 Balanced Softmax, C03 LDAM, C01 ağırlıksız) bu yüzden
  temsil kalitesinden bağımsız olarak, yalnızca karar eşikleri kaydığı için cezalandırılabilir ya da ödüllendirilebilir.
  Erken durdurma da yanlış noktada tetiklenebilir. Yerel `importer` ofsetli varyantları ayrıca üretse de **tam eğitime
  geçecek adaylar ham skorla seçiliyor**.
- MT'de dev ofseti validation'da zarar veriyor (−0,010): 7.441 kayıtlık dev'de 2 boyutlu ofset uydurmanın da kendi
  gürültüsü var. Ofsetler bootstrap ortalamalı uydurulmalı (`fit_offsets(boots>0)` zaten var).

---

## 9. Dondurulmuş T02 temsilleri üzerinde eğitimsiz / ucuz deneyler

**Kurulum:**

- Dağıtımdaki T02'nin pooler temsilleri (768 boyut) fit, dev ve validation için CPU'da çıkarıldı.
- Hizalama denetimi: yeniden üretilen logitler kayıtlı logitlerle argmax'ta %100 (dev) / %99,99 (validation) uyuştu
  (fp16 farkı ≤ 0,011).
- Kodlayıcı **dondurulmuş**. Yalnızca doğrulsal başlıklar (lojistik regresyon, C = 0,05) ve kNN uyduruldu.
- Ofsetler ve karışım ağırlıkları dev'de seçildi. Validation bir kez ölçüldü.

**Referans:** T02, dev ofsetli → **val 0,6937** (Nötr F1 0,405). Ham değer 0,6922.

| Yöntem (dondurulmuş T02 temsili) | Ne sınanıyor | val Macro-F1 (dev ofsetli) | Nötr F1 | T02'ye göre |
|---|---|---:|---:|---:|
| cRT, ağırlıksız LR, fit | sınıflandırıcıyı yeniden öğrenme | 0,6789 | 0,387 | −0,015 |
| cRT, `class_weight="balanced"` | yeniden ağırlıklandırma | 0,6820 | 0,375 | −0,012 |
| cRT, T02 güç ağırlığı p = 0,5 | aynı ağırlıkla yeni başlık | 0,6839 | 0,379 | −0,010 |
| cRT, sınıf-dengeli örneklem (Kang vd. 2020) | iki aşamalı yeniden dengeleme | 0,6886 | 0,387 | −0,005 |
| Güvenilirlik ağırlıklı başlık (OOF şüpheli × 0,5) | güvenilirlik ağırlıklı örnekleme | 0,6882 | 0,382 | −0,006 |
| Nötr uzmanı (ikili LR) + T02 füzyonu | Nötr'e özel uzman | 0,6937 (dev λ = 0) | 0,405 | 0 (uzman reddedildi) |
| kNN (k = 32, fit komşuları) | yerel etiket yapısı | 0,6913 | 0,403 | −0,002 |
| T02 + kNN karışımı (dev λ = 0,5) | geri çağırmalı düzeltme | 0,6918 | 0,406 | −0,002 |
| Yalnızca dev'de eğitilen başlık (ezberlenmemiş temsil, 5 kat) | ezber etkisi | 0,6283 | 0,296 | −0,065 |

**Ek ölçümler (kayıtlı logitler):**

| Ölçüm | Sonuç |
|---|---|
| T02, R43, R44 ve MT ikili anlaşmazlık oranı | %2,4–3,4 |
| Hataların ortak payı (iki modelden en az birinin hatası içinde ikisinin de hatası) | **%70–77** |
| 4 model, dev ofsetli eşit ağırlıklı topluluk | val 0,6946 |
| "Herhangi biri doğru" oracle Nötr duyarlılığı | 0,592 (tekil modeller 0,437–0,509) |
| G21-MT yıldız başlığından 3 sınıf (1–2/3/4–5 toplamı) | ham 0,689 · dev ofsetli 0,686 |

**[ÖP] Sonuç — darboğaz başlıkta değil, kodlayıcının ürettiği temsilde.** Aynı temsilin üzerine kurulan hiçbir başlık,
yeniden dengeleme, güvenilirlik ağırlığı, uzman veya komşuluk yöntemi T02'nin kendi başlığını geçemiyor. Hepsi 0,68–0,69
bandında. Aynı tarifle eğitilmiş modellerin hataları büyük ölçüde ortak (%70–77). Bu yüzden tohum topluluğu kazanç
vermiyor. Ancak "herhangi biri doğru" Nötr duyarlılığının 0,59'a çıkması, **farklı temsillerin** kısmen tamamlayıcı
olabileceğini gösteriyor.

---

## 10. Ön işlemede duygu bilgisi kayboluyor mu?

**Uygulanan dönüşümler** (`preprocessing.preprocess_text_series`): NFC, Türkçe I→ı / İ→i, **küçük harfe çevirme**,
kontrol karakteri → boşluk, boşluk sadeleştirme, e-posta/URL/telefon ve @kullanıcı maskesi.
**Korunanlar:** noktalama, ünlem/soru işareti, emoji, rakam, karakter tekrarı ("çoook"), olumsuzlama ekleri.

| Bilgi | Ölçüm (fit) | Sınıf | Etiket |
|---|---|---|---|
| Büyük harf | Kayıtların %54–59'unda var; sınıflar arasında benzer (Olumsuz %58,6, Nötr %54,5, Olumlu %56,7) | — | [ÖP] küçük |
| TAMAMI BÜYÜK sözcük (bağırma) | Olumsuz %1,83 · Nötr %0,52 · Olumlu %0,74 | Olumsuz ipucu | [ÖP] küçük |
| Belirteç/sözcük | küçük harf 1,363 · özgün 1,386 | — | Küçük harf parçalanmayı artırmıyor |
| [UNK] belirteç payı | küçük harf %0,192 · özgün %0,190 | — | Fark yok |
| **Emoji → [UNK]** | Fit'teki 253 farklı emojinin **190'ı** BERTurk sözlüğünde yok | Asimetrik | **[DH] bilgi kaybı** |

**[DH] Emoji kaybı asimetrik.** 👍 😊 🙂 😍 ❤ belirteçlere sahip; **👎 😡 😐 😞 🤮 💯 🥰 🤩 [UNK]** oluyor. Olumsuz/nötr
duygu emojilerinin önemli bölümü modele hiç ulaşmıyor. Uygulamadaki "👎 → Olumlu" hatası (G49) bunun doğrudan sonucudur.
**Büyüklük küçük:** en az bir [UNK] emoji içeren kayıt Olumsuz'da 89 (%2,4), Nötr'de 42 (%1,3). Macro-F1'e etkisi en
fazla birkaç binde bir olabilir [SH].

**[SH] Küçük harf ↔ cased kodlayıcı.** BERTurk *cased* ön eğitimi büyük/küçük harf ayrımlı metinle yapıldı; T02 ise
yalnızca küçük harf görüyor. Ölçüm, bunun belirteç parçalanmasını veya [UNK] oranını artırmadığını gösteriyor. Etki,
varsa, ön eğitim dağılım kaymasından gelir ve **ancak eğitimle ölçülebilir** (G37 P01 deneyi tam bunu sınar).
Beklenti küçüktür; sınıflar arası büyük harf farkı yok.

**Kesme:** max_len 72'de kayıtların %0,7'si kesiliyor (G32). Etkisi ihmal edilebilir.

**Sonuç:** Ön işleme darboğazın ana nedeni değil. Tek doğrulanmış kayıp emojilerdir ve küçüktür.

---

## 11. Aynı veri setiyle elde edilmiş doğrulanabilir sonuçlar (literatür, Kaggle, GitHub)

Arama: Kaggle veri seti sayfası, Google Scholar/DergiPark, GitHub, Hugging Face. **Bu çalışmada hiçbir tam metin
okunmadı**; aşağıdakiler arama sonucu özetlerinden alınmıştır.

| Kaynak | Veri | Sonuç | Bu projeyle karşılaştırılabilir mi? |
|---|---|---|---|
| Kaggle: *Trendyol Product Reviews and Ratings Dataset* (alpsencerzdemir) | Bu proje verisi | Herkese açık, sayısal sonuç veren bir defter **bulunamadı** | — |
| Black Sea J. Eng. Sci. — *Green Sentiment Analysis in E-Commerce Reviews* | Trendyol "yeşil ürün" yorumları, 3 sınıf | BERTurk **doğruluk 0,91 · Macro-F1 0,67**; en zor sınıf Nötr | **Yakın ama farklı veri** — aynı tablo: yüksek doğruluk, ≈0,67 Macro-F1, zayıf Nötr |
| Teke vd., AKÜ FEMÜBİD 2025 — *BERTurk-Based Sentiment Analysis on E-Commerce Multi Domain Product Reviews* | Trendyol, 6 kategori, ≈73.400 yorum (kendi kazıması) | BERTurk doğruluk %96 (özgün) / %93 (alt örneklenmiş) | Hayır: Macro-F1/Nötr F1 özette yok; alt örnekleme **doğruluğu düşürdü** |
| MDPI Applied Sciences 2026 — çok platformlu çerçeve | Trendyol + Amazon TR + Hepsiburada, 183 bin | BERTurk-128k Macro-F1 0,924 | Hayır: farklı veri birleşimi, etiket şeması/denge farklı |
| Hugging Face 3 sınıflı Türkçe modeller (ör. savasy, TRSAv1 tabanlılar) | Dengeli veri | Yüksek Nötr başarımı | Hayır: dengeli test; doğal dağılımda kıyas yok |

**Sonuç:** Aynı veri seti ve aynı 1–2/3/4–5 eşlemesiyle doğrulanabilir bir Macro-F1 bulunamadı. En yakın bağımsız sonuç
(Trendyol yeşil ürün yorumları, BERTurk, Macro-F1 0,67, doğruluk 0,91) bu projenin T02 sonucuyla neredeyse aynıdır. Bu
bir kanıt değil ama tutarlı bir işarettir: **yıldızdan türetilmiş, doğal dağılımlı Türkçe e-ticaret verisinde BERTurk
ince ayarı ≈0,67–0,70 Macro-F1'de kalıyor**. Yüksek Macro-F1 bildiren çalışmalar ya dengeli test kümesi ya da farklı
etiketleme kullanıyor.

**Bağlantılar (yalnız özet düzeyinde görüldü):**

- [Kaggle veri seti](https://www.kaggle.com/datasets/alpsencerzdemir/trendyol-product-reviews-and-ratings-dataset/discussion)
- [Black Sea J. Eng. Sci.](https://dergipark.org.tr/en/pub/bsengineering/article/1836772)
- [Teke vd., AKÜ FEMÜBİD](https://dergipark.org.tr/en/pub/akufemubid/article/1537513)
- [MDPI Applied Sciences](https://www.mdpi.com/2076-3417/16/12/5849)
- [savasy/bert-base-turkish-sentiment-cased](https://huggingface.co/savasy/bert-base-turkish-sentiment-cased)

---

## 12. Daha önce denenmiş yöntemler (gerekçesiz yeniden önerilmez)

| Yöntem | Sonuç | Kaynak |
|---|---|---|
| TF-IDF + LR/SVM (klasik) | val 0,657 | G091 |
| BERTurk ağırlıksız CE | val 0,651 (yarım epokta seçildi) | T01 |
| BERTurk ağırlıklı CE p = 0,5 | val 0,692, test 0,677 | T02 |
| T02 + sözlüksel füzyon | seçilmedi | T04 |
| Tohum 43/44 | 0,692 / 0,684 | G21 |
| CE3 + 0,5·CE5 çok görevli | 0,695 | G21-MT |
| 3 tohumlu topluluk | 0,695 (GA 0'ı içeriyor) | G21 |
| Sonradan logit/ofset ayarı | kazanç yok (τ ≈ 0) | G21, G32-C07; bu raporda yeniden doğrulandı |
| Sıcaklık / vektör / izotonik kalibrasyon | yalnız sıcaklık | G32 |
| G37 06 adayları (P, B, C, D, E, F, G, H, I) | **henüz sonuç yok** | Etkin Colab |

Bu rapordaki öneriler bu listeyle çakıştığında farkı açıkça belirtilmiştir.

---

## 13. İstenen dört yöntem ailesinin değerlendirmesi

### 13.1 İki aşamalı temsil öğrenme + sınıflandırıcıyı yeniden dengeleme (Kang vd. 2020, cRT/LWS)

- **Ölçüldü (dondurulmuş T02).** cRT'nin dört biçimi T02'nin gerisinde kaldı (−0,005 … −0,015) [ÖP].
- **Mevcut deneylerden farkı.** G37'deki B06 (ertelenmiş örnekleme) ve C10 (ertelenmiş ağırlık) yeniden dengelemeyi
  **ince ayar sırasında**, kodlayıcıyı da güncelleyerek yapıyor. cRT ise kodlayıcıyı dondurur. Bu rapor, dondurulmuş
  T02 temsilinde başlığı yeniden dengelemenin işe yaramadığını gösteriyor.
- **Neden işe yaramadı.** T02 zaten ağırlıklı CE ile ortak eğitildi; karar eşiği dengede. Kang vd.'nin kazancı,
  temsili ağırlıksız eğitilmiş ve başlığı çoğunluğa yığılmış modellerden gelir. Burada bu ön koşul yok.
- **Öneri.** GPU'da cRT koşturmayın. İki aşamalı fikir ancak 1. aşama temsili **değiştiriyorsa** anlamlıdır (C10/B06
  zaten sırada).

### 13.2 Güvenilirlik ağırlıklı örnekleme

- **Ölçüldü (başlık düzeyinde).** OOF şüpheli kayıtlara 0,5 ağırlık → val 0,6882 (T02 0,6937) [ÖP].
- **Mevcut deneylerden farkı.** G37'de I02 (OOF ağırlığı), I04 (veri haritası) ve I05 (müfredat) aynı fikri kodlayıcı
  düzeyinde sınıyor.
- **Risk.** Şüpheli payı Nötr'de en yüksek (%24,5). Güvenilirlik ağırlığı, azınlık sınıfın zaten az olan sinyalini
  orantısız biçimde azaltır. Ayrıca "şüpheli" kayıtların büyük bölümü gerçek belirsizliktir, yanlış etiket değil (3★'ın
  doğası). Bunları bastırmak test dağılımındaki aynı belirsiz kayıtlarda modeli daha da kararsız bırakabilir [SH].
- **Öneri.** Düşük öncelik. Yalnızca I ailesi pilotları ofset-adil sıralamayla (§14.0) açık kazanç gösterirse tam
  eğitime alınmalı.

### 13.3 Nötr sınıfına özel uzman modeller

- **Ölçüldü (dondurulmuş).** Nötr'e karşı ikili uzman, füzyon ağırlığı dev'de **0** seçildi. Uzman hiçbir ek bilgi
  getirmiyor [ÖP].
- **Mevcut deneylerden farkı.** G37 F02 (Nötr-önce hiyerarşi) ve F03 (bire-karşı-hepsi) aynı kodlayıcıyı paylaşıyor;
  temsil sorunu ortak.
- **Anlamlı olabilecek tek biçim.** Ayrı bir kodlayıcıyla (ör. farklı ön eğitimli model) eğitilmiş bir Nötr uzmanı.
  Bu, fiilen §14.1'deki "çeşitli kodlayıcı" önerisinin özel bir durumudur.
- **Öneri.** Ayrı bir yol olarak açmayın; çeşitli kodlayıcı topluluğu içinde değerlendirin.

### 13.4 Alana uyarlanmış ön eğitim (DAPT / TAPT)

- **Denenmedi.** G37 kayıt defterinde yok; tamamen yeni bir eksen.
- **Ayrım.** DAPT (Gururangan vd. 2020) büyük alan korpusu ister; burada dış veri yasak. Yapılabilecek olan **TAPT**:
  yalnızca fit metinleri (≈67 bin kısa yorum) üzerinde maskeli dil modeli sürdürmesi, ardından T02 tarifiyle ince ayar.
  Dev/validation/test metinleri MLM'de **kullanılmamalıdır**.
- **Gerekçe [SH].**
  - Yorumlar gündelik dilde; %7,5'inde Türkçe karakter yok ("cok", "saglikli") ve bu alt grupta Olumsuz F1 0,58 (G32).
  - Olumsuz/nötr emojilerin çoğu [UNK]. TAPT öncesinde bu emojiler sözlüğe yeni belirteç olarak eklenirse MLM
    gömmelerini öğrenebilir.
- **Karşı kanıt.** Darboğaz dil anlama değil, etiket belirsizliği (§7). Olumlu F1 zaten 0,967. TAPT, 3★'ın metinde
  ayırt edilemezliğini çözmez.
- **Maliyet.** T4'te yaklaşık 30–60 dk MLM + bir T02 ince ayarı (≈10–20 dk).

### 13.5 Diğer yönler için kısa not

- **Daha uzun eğitim (E07).** Dev F1 yarım epokta 0,672 ve yatay. Beklenti düşük.
- **Örnekleme (B).** Yeni Nötr bilgisi eklemez, tekrarı 12–21 kata çıkarır. Teke vd. (2025) alt örneklemenin
  doğruluğu düşürdüğünü bildirir. Ancak ham argmax sıralaması yüzünden G37'deki B pilotları **haksız biçimde
  değerlendirilebilir** (§8.3).

---

## 14. En yüksek potansiyelli üç çözüm

Hiçbir kazanç garanti edilmez. Önerilen tüm eğitimler GPU gerektirir. Sıralama: (ölçülmüş kanıt gücü) × (beklenen etki)
÷ (maliyet). Önerilerin tamamı etkin G37 oturumu **bittikten sonra**, ayrı bir paket sürümünde uygulanmalıdır.

### 14.0 Ön koşul — seçim protokolünü düzeltin (eğitim gerektirmez, yerelde yapılabilir)

Bu bir başarım yöntemi değil. Ama gerçek kazançları görünür kılan ve sahte kazançları eleyen tek doğrulanmış düzeltmedir.
Etkin G37 sonuçları yerele geldiğinde **`importer` aşamasında** uygulanabilir; Colab'a dokunmak gerekmez.

1. **Ofset-adil karşılaştırma.** Her adayı dev'de **bootstrap ortalamalı** ofsetlerle (`decision.fit_offsets(boots=200)`)
   karşılaştırın. Ham argmax pilot sıralamasını ikincil bilgi olarak tutun. Gerekçe: T01'de ham ↔ ofsetli fark +0,022
   (§8.3).
2. **Gürültü eşiği.** Dev'de eşleştirilmiş fark standart hatası ≈0,007. **+0,015'ten küçük pilot farklarını eşit
   sayın**. Tam eğitime geçecek adayı aile kazancından değil, bu eşikten seçin.
3. **Kazananın laneti düzeltmesi.** Pilotta seçilen en iyi adayın tam eğitim sonucunu yalnızca validation'da ve 3 tohumla
   raporlayın. Tek tohumlu +0,005'lik farkları raporlamayın (tohum SH ≈0,005).
4. **Kontrol noktası seçimi (sonraki paket).** Erken durdurmayı dev **NLL** ya da ofsetli Macro-F1 ile yapın. Örnekleme
   deneylerinde ham argmax, önsel kaydığı için yanlış noktada durmaya yol açabilir.

### 14.1 Çözüm 1 — Farklı ön eğitimli kodlayıcılardan dev'de ağırlıklandırılmış topluluk

**Kanıt:**

- [ÖP] Aynı tarifin dört modeli hatalarının **%70–77'sini paylaşıyor**. Eşit topluluk 0,6946'da kalıyor.
- [ÖP] Modellerden en az birinin doğru bildiği Nötr payı **0,59**; tekil modeller 0,44–0,51.
- [ÖP] Dondurulmuş T02 temsili üzerinde hiçbir başlık iyileşme vermiyor. Kazanç ancak **farklı bir temsil** ile gelebilir.

**Mevcut deneylerden farkı:**

- G21-ENS aynı kodlayıcı ve aynı tariften üç tohumdu (çeşitlilik %2,6 anlaşmazlık).
- G37 D01–D05 farklı kodlayıcıları **tek başına** sınıyor. J ailesi topluluğu kurabiliyor ama yalnızca tam eğitime
  geçen adaylardan; pilot sıralaması (§14.0) kodlayıcıları erken eleyebilir.

**Yapılacak:**

1. G37'den gelen D01 (BERTurk 128k), D02 (ELECTRA) ve D03 (TabiBERT) tam eğitim çıktılarını, tek başına T02'yi geçmeseler
   bile T02 ve G21-MT ile birleştirin.
2. Ağırlıkları ve ofsetleri yalnızca dev'de, bootstrap ortalamalı olarak uydurun.
3. Kabul ölçütü: ikili hata ortaklığı < %60 **ve** validation'da 3 tohumla ≥ +0,015.

**Maliyet ve risk:**

- Çıkarım maliyeti 3–4 kat; CPU gecikme sınırı (60 ms) aşılabilir. Bu durumda dağıtım yerine damıtma gerekir.
- Beklenen etki ölçülmedi [SH]. Literatürde çeşitli kodlayıcı toplulukları genelde birkaç puan getirir.

### 14.2 Çözüm 2 — Belirsizliği hedefe yansıtan yumuşak / sıralı etiket eğitimi

**Kanıt:**

- [ÖP] 3★, 2★ ile 4★ arasında bir geçiş bölgesi (merkez kosinüsleri 0,75 / 0,85). Nötr siluet −0,20.
- [ÖP] Model fit Nötr'ünü 0,64 F1'de ezberliyor, dev'de 0,38'de kalıyor. Sert tek-sıcak hedef çelişkili kayıtların
  ezberini zorluyor.
- [ÖP] Belirsizlik ölçülebilir: aynı metin grubunun etiket dağılımı ve yıldız mesafesi.

**Mevcut deneylerden farkı:**

- G21-MT sert CE5 yardımcı hedefiydi. Yıldız başlığından 3 sınıf kodlaması kazanç vermedi (0,686–0,689; bu raporda
  ölçüldü). **Sert 5 sınıflı hedef işe yaramadı; bu yön tekrar önerilmiyor.**
- Önerilen: **yumuşak** hedefler.
  - G02 — yıldız üzerinde Gauss etiket dağılımı.
  - I01 — aynı metin grubunun ampirik dağılımı.
  - C07 — ordinal komşu yumuşatma.
- Bunlar G37'de pilot olarak var. Önemli olan, §14.0'daki adil sıralamayla değerlendirilmeleri ve en iyisinin
  §14.1 topluluğuna bir üye olarak katılmasıdır (farklı hedef → farklı hata).

**Kabul ölçütü:** dev'de dev kaybının artmaya başladığı epok gecikmeli, fit–dev Nötr açığı küçük **ve**
validation'da ≥ +0,015.

**Risk:** Belirsizliği modellemek karar sınırını yumuşatır. Macro-F1'e dönüşümü ancak dev ofsetleriyle sağlanır.
Beklenti küçük–orta, ölçülmedi [SH].

### 14.3 Çözüm 3 — Görev uyarlamalı ön eğitim (TAPT) + emoji sözlük genişletmesi

**Kanıt:**

- [DH] 253 farklı emojinin 190'ı [UNK]. Olumsuz/nötr emojiler sistematik biçimde kayboluyor (👎 → Olumlu hatası).
- [ÖP] Türkçe karakter içermeyen kayıtlarda Olumsuz F1 0,58 (genel 0,72).
- Hiç denenmedi; kayıt defterinde yok.

**Yapılacak:**

1. Fit'teki en sık [UNK] emojileri (ör. ilk 50) tokenizer'a ekleyin.
2. Yalnızca fit metinleriyle MLM sürdürün (yaklaşık 3–10 epok, LR 5e-5).
3. Ardından A00 tarifini aynen koşturun ve A00 ile tek faktör karşılaştırması yapın.

**Kabul ölçütü:** validation'da 3 tohumla ≥ +0,015 **ve** emoji / Türkçe karaktersiz alt gruplarda iyileşme.

**Risk:**

- Darboğaz etiket belirsizliği olduğu için toplam kazanç sınırlı olabilir. En olası kazanç Olumsuz F1'de.
- MLM'e validation/test metni katılırsa sızıntı olur; katılmamalıdır.
- Ölçülmedi [SH].

### 14.4 Bilinçli olarak üç çözüm arasına alınmayanlar

| Yöntem | Neden |
|---|---|
| cRT / LWS (dondurulmuş) | Bu raporda ölçüldü, T02'nin gerisinde |
| Karar eşiği / ofset ayarı | Oracle tavanı +0,004 |
| Aynı kodlayıcıyla tohum topluluğu | Hata ortaklığı %70–77; val +0,003 |
| Nötr uzmanı (aynı temsil) | Füzyon ağırlığı 0 |
| Daha uzun eğitim | Dev F1 yarım epokta doyuyor |
| Daha agresif örnekleme | Yeni bilgi yok, tekrar 12–21×; literatürde doğruluk kaybı |
| Etiket/veri değiştiren her şey | Proje kısıtı |

### 14.5 Gerçekçi beklenti

Text-only modellerin bu veri ve bu 3 sınıf eşlemesiyle ulaşabileceği üst sınır **bilinmiyor**. Ancak şu iki gözlem
birlikte, 0,73+ Macro-F1 hedefinin yalnızca model değişikliğiyle ulaşılmasının olası olmadığını gösteriyor:

- Bağımsız yakın çalışmanın BERTurk Macro-F1 değeri 0,67.
- 3★'ın temsil uzayında ayrı bir küme olmaması.

Bu bir mazeret değil, ölçülmüş bir kısıttır. Bu yüzden 14.1–14.3 belirsizliği azaltmayı değil, ondan kalan öğrenilebilir
sinyali en iyi biçimde kullanmayı hedefliyor.

---

## 15. Sınırlılıklar

- Validation daha önce seçimde kullanıldı; bu rapordaki tüm sayılar geliştirme sonucudur. Hiçbir öneri özgün testte
  ölçülmedi ve ölçülmemelidir (test, son seçimden sonra bir kez kullanılır).
- Dondurulmuş temsil deneyleri **yalnızca T02 kodlayıcısının** temsilini kullanır. Kodlayıcının yeniden eğitilmesiyle
  elde edilecek değişiklikleri ölçmez; yalnızca o yönün sinyal verip vermediğini gösterir.
- fit temsilleri, T02'nin eğitildiği kayıtlardan gelir (ezberlenmiş). fit'te uydurulan başlıklar bu yüzden iyimser
  özellikler görür; dev'de uydurulan başlık bu etkiden arınmıştır.
- GradScaler'ın gerçek GPU koşularında kaç adım atladığı ölçülmedi (GPU yok).
- Literatür kaynaklarının tam metinleri okunmadı.
- Etkin G37 Colab oturumunun ara sonuçları görülmedi; oradaki pilotlar bu rapordaki bazı hipotezleri zaten sınıyor
  olabilir.
