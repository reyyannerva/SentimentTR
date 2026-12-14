# G58–G70 — Veri Odaklı NLP İyileştirme ve Performans Kurtarma Raporu

**Tarih:** 2026-12-14 · **Dal:** `g17-iyilestirme` · **Başlangıç kontrol noktası:** `git tag g58-baslangic-kontrol-noktasi`

**Kapsam:** G57 sonuçlarının kurtarılması ve raporlama hatasının giderilmesi; veri seti literatürü; ham veri ve ETL adli
incelemesi; Türkçe ön işleme laboratuvarı; etiket kalitesi; insan doğrulama protokolü; ürün bağlamı ve özellik
mühendisliği; sınıf dengesizliği; düşük maliyetli tarama; birleştirme deneyleri ve karar.

**Değiştirilmeyenler:** ham ve işlenmiş veri, özgün etiketler, bölümleme, test bölümü, T02 ve dağıtımdaki uygulamanın
çıkarım yolu. Test bölümü bu çalışmanın **hiçbir aşamasında okunmadı**. Bütünlük denetimi: 14/14 (§20).

**Etiketler:** **[ÖL]** ölçülmüş olgu · **[HİP]** sınanmamış ya da yalnız dolaylı desteklenen hipotez.

Kanıtlar `reports/data_centric_research/` altındadır. Her deney `deney_kaydi.jsonl` dosyasında kayıtlıdır: hipotez,
yapılandırma, veri parmak izi, tohum, süre ve metrikler.

---

## 1. Yönetici özeti

**Hedefe ulaşılamadı. Bunun nedeni ölçüldü.** Bu çalışmada ölçülen en iyi validation sonucu şöyle:

| Ölçüt | Değer | T02'ye fark |
|---|---|---|
| Macro-F1 | 0,6999 | +0,006 (%95 GA −0,004 … +0,016, Holm p = 1,0) |
| Nötr F1 | 0,402 | — |
| Olumsuz F1 | 0,731 | — |

Bu sonucu, 8 transformer çıktısı + MT yıldız başlığı + TF-IDF'nin dev'de çapraz uydurulan yığını verdi. Hedef
Macro-F1 ≈ 0,85 ve Nötr F1 ≈ 0,60'tı.

**On bir aday ve birleşim [ÖL].**

- Üç mimari aileden modeller denendi: BERTurk, XLM-R large ve Qwen3. Ayrıca on iki ön işleme görünümü, ürün bağlamı,
  dilsel özellikler, gürültü-farkında ağırlık, sıralı karar ve seçici tahmin sınandı.
- Hiçbiri Nötr F1'i **0,41**'in, Macro-F1'i **0,70**'in anlamlı biçimde üstüne çıkaramadı.

**Kök neden: etiket tanımı [ÖL].** Darboğaz model kapasitesi ya da ön işleme değil, yıldızdan türetilmiş etiket
tanımıdır.

- 3★ yorumların %33,5'inde karşıtlık bağlacı ("ama, fakat, ancak") var. Bu oran Olumlu'da %11,0. Nötr sınıf büyük
  ölçüde **karışık duygudur**, duygusuzluk değil.
- Tekrar eden kısa Nötr metinlerinde, metin-yalnız en iyi karar Nötr'ün yalnız **%21,6**'sını bulabilir. Aynı metin
  çoğunlukla 4–5★ almıştır.
- Sekiz modelin "herhangi biri doğru" tavanı, imkânsız bir kâhin seçiciyle bile Nötr duyarlılığında **0,68–0,72**'de
  kalıyor.
- Literatürde aynı tablo var: yıldız-türetilmiş Nötr vekilinin insan yargısıyla uyumu zayıftır (§2).
- 0,85+ Macro-F1 bildiren Türkçe çalışmalar ya **LLM/insan etiketi** ya da **dengeli test** kullanıyor.

**Uygulananlar:**

- G57 raporlama hatası giderildi, 3 regresyon testi eklendi. Kayıp tablonun sayıları kurtarılan dizilerden birebir
  yeniden üretildi.
- Qwen3-1.7B'yi haksız yere eleyen gradyan akışı denetimi düzeltildi.
- Yalıtılmış araştırma katmanı (`src/sentimenttr/datacentric/`) ve 12 ön işleme görünümü eklendi.
- Confident Learning, bu ortamda kendi uygulamasıyla ve birim testle çalıştırıldı.
- İki insan inceleme kuyruğu ve yeni kör etiketleme aracı hazırlandı.
- Model Laboratuvarı'na "Araştırma (G37–G70)" sekmesi eklendi ve gerçek tarayıcıda 26 senaryoda hatasız sınandı.

**Dağıtım: T02 korunur.** Bu kararı hiçbir aday değiştirmedi; yeni GPU defteri hazırlanmadı (§15).

**0,85'e giden tek bilimsel yol görev tanımının değişmesidir.** Bu da insan etiketiyle dilsel duygu (§17–18) demektir
ve **sahibin onayını gerektirir**.

---

## 2. Aynı veri setiyle ilgili literatür bulguları (G60)

Tam matris: `g60_literatur_matrisi.csv`.

**Doğrulama düzeyi uyarısı.** Bu oturumda sayfa okuma aracı izin denetiminde reddedildi. Aşağıdaki bilgiler **arama
sonucu özetlerinden** alınmıştır. Tam metinler okunmadı; her satırın doğrulama düzeyi matriste ayrıca yazılıdır.

| Kaynak | Aynı veri mi? | Etiket / test | Bildirilen | Karşılaştırılabilir mi? |
|---|---|---|---|---|
| Kaggle *Trendyol Product Reviews and Ratings Dataset* (alpsencerzdemir) | **Evet** | 1–5★ | Sayısal sonuç veren herkese açık defter **bulunamadı** | — |
| Özden, *Black Sea J. Eng. Sci.* (yeşil ürün yorumları) | Hayır (özete göre "Trendyol Product Comments") | 3 sınıf, doğal | BERTurk **Macro-F1 0,67** | Kısmen; T02 ile aynı bant |
| Teke vd. 2025, AKÜ FEMÜBİD | Hayır (≈73,4 bin, kendi kazıması) | 3 sınıf | Yalnız doğruluk %93–96 | Hayır |
| *A Unified AI Framework…*, Appl. Sci. 2026, 16(12), 5849 | Hayır (Trendyol + Amazon TR + Hepsiburada, 183.333) | **LLM destekli etiket, sınıf başına 61.111 (dengeli)** | BERTurk-128k Macro-F1 **0,924** | **Hayır** |
| arXiv 2609.19151 (uygulama yorumları) | Hayır | 3★ vekili ↔ insan | Nötr uyumu F1 **0,138**; insan–insan κ 0,894 | Yöntemsel kanıt |
| arXiv 2607.11873 | Hayır | yıldız kuralı ↔ insan | κ 0,66; Nötr en zayıf sınıf | Yöntemsel kanıt |

**Sonuç [ÖL — arama düzeyinde].** Tam olarak bu veri setiyle, 3 sınıflı ve Nötr'ü koruyan, yüksek Macro-F1 bildiren
**doğrudan karşılaştırılabilir bir çalışma bulunamadı**.

MDPI makalesindeki 0,92'nin iki kaynağı var: (i) yıldız yerine LLM etiketi ve (ii) dengeli test. İkisi de bu projede
yasak ya da kapsam dışıdır. Bu sayı bizim görevimize hedef olarak taşınamaz. DOI biçimden türetildi ve doğrulanmadı.

---

## 3. Önceki deney envanteri

Ayrıntı: `docs/g56_egitim_kok_neden_raporu.md` §1, §12; `reports/g37_kurtarma/`.

| Aile | Yapılandırma | Bütçe | Validation Macro-F1 (dev ofsetli) | Durum |
|---|---|---|---|---|
| Klasik TF-IDF (G091) | sözcük + karakter, LR/SVC | CPU | 0,657 | taban |
| T01 / T02 | BERTurk, ağırlıksız / güç ağırlıklı CE | GPU ~5 / ~10 dk | 0,674 / **0,694** | T02 dağıtımda |
| G21 R43/R44/MT | T02 tarifi tohum / CE3+CE5 | CPU | 0,696 / 0,688 / 0,685 | terfi yok |
| G37 (69 koşu) | 54 pilot + 11 tam + 4 tohum; örnekleme, kayıp, kodlayıcı, yumuşak etiket | ≈288 dk GPU | tam koşular 0,676–0,691 | hepsi Holm p = 1,0 |
| G57 K1b | Qwen3-0,6B + LoRA r16 | 44 dk | 0,648 | reddedildi |
| G57 K2 | BERTurk + TAPT + emoji belirteçleri | 8 + 14 dk | 0,689 | reddedildi |
| G57 K2-S43 | K2 tohum 43 (aynı TAPT) | 13 dk | 0,684 | — |
| G57 K3 | XLM-R large, LLRD 0,9 | 47 dk | 0,682 | reddedildi |

**Tekrarlanmaması gerekenler** (ölçülmüş başarısızlık):

- örnekleme ve dengeleme aileleri
- focal / LDAM / Balanced Softmax
- dondurulmuş temsil üzerine başlık
- tohum toplulukları
- TAPT
- daha büyük kodlayıcı
- 0,6B ölçeğinde LoRA'lı dil modeli

---

## 4. G57 kurtarma ve hata çözümü (G59)

### Kurtarılan ve kurtarılamayan artefaktlar

**Kurtarılan [ÖL].** `D:\g57_ara_{K1b,K2,K3,K2-S43}_*.zip` paketleri SHA-256 manifestleriyle doğrulanarak
`artifacts/evaluation/g57/import/` altına açıldı. Her koşu için şunlar mevcut:

- metrikler, eğitim geçmişi, yapılandırma
- dev/val log-olasılıkları
- belirteçleyici
- fp16 ağırlıklar

Yerel etiketlerle yeniden hesaplama Colab metrikleriyle **birebir** uyuştu (`g57_ice_aktarma.json`,
`recompute_mismatch = False`).

**Kayıp:**

- son paket, `g57_ozet.json`, çalışma günlüğü, bütçe dosyası
- K1 (Qwen3-1.7B) uygunluk ölçümü (elenen adayın ara paketi yoktur)

### Kök nedenler

**1. [DH] Tohum ortalaması tekil koşunun üzerine yazılıyordu.** Doğrulama koşusundan sonra `results["K2"]` dizini ve
metrikleri `K2-ORT` ile değiştiriliyordu.

- Sonuç tablosunda "K2" adıyla görünen **0,6945** aslında K2 + K2-S43 ortalamasıdır.
- Tek tohumlu K2 **0,6892**'dir.
- Kurtarılan dizilerden yeniden üretildi: 0,6945 ve füzyon **0,6949** (ağırlıklar T02 0,1 · K1b 0,1 · K2-ORT 0,5 ·
  K3 0,3).

**2. [DH] Geçmişi olmayan dizin grafik aşamasını çökertti.** `K2-ORT` dizininde yalnız `logp_*.npy` vardı;
`figures()` her girdi için `history.csv` okudu ve `FileNotFoundError` verdi. Grafik adımı özet ve son paketten önce
çalıştığı için **hiçbiri yazılmadı**.

**3. [DH, mekanizma en olası] Qwen3-1.7B haksız yere elendi.**

- Gradyan akışı denetimi ilk geri yayılımda yapılıyordu. Bu adımda fp16 GradScaler ölçeği 2¹⁶'dır.
- O adımdaki NaN gradyan `abs().sum() > 0` testinde yanlış sonuç verir; LoRA-B "sıfır" sayılır ve aday elenir.
- K1b'de bile ölçüm adımlarının 5/12'si taşma nedeniyle atlandı.
- 1,7B günlüğü kayıp olduğu için bu mekanizma doğrudan doğrulanamadı.

**4. [ÖL] Dev iyimserliği.** Kontrol noktası seçimi, ofset ve devam kuralı aynı dev'i kullandı. K2 dev'de T02'den
+0,024 iyi görünürken validation'da −0,005 kaldı. G56'daki kazananın laneti bulgusu yeniden ölçülmüş oldu.

**5. Tasarım notu.** K2-S43 aynı TAPT ağırlıklarından başladı (`tapt_minutes = 0`). Bu bir hata değil, ama tohum
doğrulaması yalnız ince ayar varyansını ölçer.

**Kimlik hizalaması [ÖL].** Dört koşunun dev (7.441) ve val (15.949) boyutları yerel bölümlerle birebir; etiket kimliği
uyuşmazlığı yok.

### Düzeltmeler (commit `c66e56e`)

| Düzeltme | Yer |
|---|---|
| Tekil koşular korunur; ortalama ayrı bir `K2-ORT` girdisidir (`history=False`); füzyonda tekil tohumlar yerine ortalama kullanılır | `pipeline.seed_average` |
| Geçmişi olmayan girdiler atlanır; grafik hatası özet ve paketi engellemez | `figures()` |
| Akış denetimi **ilk uygulanan güncellemede** yapılır; inf/NaN ayrı sayılır | `benchmark()` |
| 3 regresyon testi | `tests/test_transfer.py` |
| Paket ve defter 07 yeniden üretildi (paket SHA `1f8c504d…`) | — |

---

## 5. Ham veri ve ETL bulguları (G61)

Kaynak: `g61_veri_adli.json`, `grafikler/g61_*.png`.

**Sayım uzlaşması [ÖL].** Ham 110.180 → Silver 106.304 (3.876 tam satır kopyası) → train 74.409 / val 15.949 /
test 15.946. Başka kayıt çıkarılmadı.

**Kodlama [ÖL].** Ham dosya geçerli UTF-8. Konsoldaki "�" görüntüsü yalnız konsol kodlamasıdır. Gerçek U+FFFD
bozulması tüm veride 2 kayıtta, train+val'de 1 kayıtta var. HTML varlığı ya da etiketi yok.

**ETL bilgi kaybı [ÖL].** `clean_text` küçük harfe çevrilir; harf korunmuş görünüm G37'den beri araştırmada mevcuttur.
Taramada harf korumanın (P0, P3) küçük harfe (P2) üstünlüğü yok (§6). Bu, G56'daki ölçümle tutarlı.

**Sınıf başına olgular [ÖL]** (train + val):

| Olgu | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Karşıtlık bağlacı | %19,1 | **%33,5** | %11,0 |
| Olumsuzluk eki (-mA-) | %42,7 | %29,0 | %13,8 |
| Olumsuzlama sözcüğü | %28,2 | %18,0 | %5,6 |
| Beden/kalıp ifadesi | %19,5 | %21,4 | %12,4 |
| Fiyat ifadesi | %4,1 | %7,5 | %8,9 |
| ≤ 2 sözcük | %5,8 | %8,4 | %8,9 |

Nötr'ün belirleyici özelliği **karışık duygu**dur: olumlu ve olumsuz ifadeler aynı yorumda birlikte bulunur.

**Şablon tekrarı [ÖL].** 509 normal anahtar ≥ 5 farklı üründe görülüyor. Bunlar 8.673 kaydı kapsıyor (%96 Olumlu).
Çoğu "çok güzel" türünden 1–3 sözcüklük genel ifadelerdir.

**Yakın kopya çakışması [ÖL].** Özgün bölümleme birebir metin gruplarını ayırıyor. Normalleştirmeden sonra (harf tekrarı
ve noktalama) val kayıtlarının %9,0'ı fit'teki bir anahtarla örtüşüyor. Bunlar ortalama 2,4 sözcüklük genel ifadelerdir.

Bu sızıntı değildir: dilin doğal tekrarıdır ve etiketleri çelişkilidir (§7). Yine de gelecekteki iç bölümlemelerde
normal anahtara göre gruplama önerilir. `internal_folds(by=…)` bunu destekler.

**Ürün [ÖL].** fit'te 731 ürün var; ürün başına medyan 52 kayıt. Validation kayıtlarının %99,99'unun ürünü fit'te
görülmüş, çünkü bölümleme ürüne göre değil metne göre yapıldı.

---

## 6. Türkçe ön işleme bulguları (G62)

Uygulama: `src/sentimenttr/datacentric/onisleme.py`.

**Görünümler (P0–P11):**

| Kod | Görünüm |
|---|---|
| P0 | özgün maskeli metin |
| P1 | NFC + boşluk onarımı |
| P2 | Türkçe-bilinçli küçük harf |
| P3 | güvenli karakter onarımı |
| P4 | denetimli gayriresmî yazım |
| P5 | harf tekrarı + `<UZAT>` |
| P6 | emoji → Türkçe ad belirteci |
| P7 | noktalama belirteçleri |
| P8 | olumsuzlama kapsamı + -mA- eki |
| P9 | kaba kök |
| P10 | karşıtlıktan sonraki yan cümle |
| P11 | birleşim |

Kök bulma, durak sözcük atma ve yazım düzeltme **bilinçli olarak yoktur**: "değil", "hiç" ve -mA- gibi duygu taşıyan
birimleri silerler.

**Protokol.** Yalnız fit'te eğitim (TF-IDF + LR, C = 0,25 dev'de seçildi); değerlendirme dev'de, çapraz uydurmalı
ofsetle.

**Sonuç [ÖL]:**

| Görünüm | dev Macro-F1 | Nötr F1 |
|---|---:|---:|
| **P4** | **0,665** | **0,356** |
| P11 | 0,663 | 0,352 |
| P5 | 0,662 | 0,344 |
| P1 | 0,661 | 0,336 |
| P2 (referans) | 0,656 | 0,329 |
| P10 | **0,638** | 0,326 |

- Tüm farklar dev gürültü eşiğinin (≈0,015, G56) altında.
- P10 yan cümleyi tekrar ederek yanlış sinyal ekledi.
- **Hiçbir ön işleme görünümü transformer yeniden eğitimini gerekçelendirecek kazanç göstermedi.**
- Sınırlılık: TF-IDF sonuçları transformer'a birebir taşınmaz. Emoji kaybı G57 K2'de transformer düzeyinde zaten sınandı
  (−0,005).

---

## 7. Etiket kalitesi bulguları (G63)

Kaynak: `g63_etiket_kalitesi.json`. Yöntem: fit üzerinde 5 katlı, grup-ayrık OOF (TF-IDF, OOF Macro-F1 0,644) ve
Confident Learning (Northcutt vd. 2021, `prune_by_noise_rate`).

cleanlab NumPy < 2 sürümünü zorlayıp ortamı bozduğu için kaldırıldı. Yöntem `datacentric/etiket.py` içinde uygulandı;
iki birim test elle hesaplanmış örnekle ve yerleştirilmiş çevirmelerle (> %95 yakalama) doğruluyor.

**Bayraklı pay [ÖL]:**

| Kırılım | Bayraklı pay |
|---|---:|
| Olumsuz | %24,5 |
| **Nötr** | **%33,0** |
| Olumlu | %7,3 |
| 2★ | **%42,0** |
| 3★ | %33,0 |
| 4★ | %25,5 |
| 5★ | %4,6 |

- Bayraklar komşu yıldızlarda yoğunlaşıyor (2★ ↔ 3★ ↔ 4★).
- G19 ile örtüşme Jaccard 0,48: aynı bölge, farklı model.

**Yıldız–metin tutarsızlığı [ÖL].** "Çok olumlu metin" ama 1–2★: 26 kayıt. "Çok olumsuz metin" ama 4–5★: 17 kayıt. Bu
yargı OOF modelinindir, insanın değil.

Açık tutarsızlık nadirdir. Sorun bariz yanlış etiket değil, **gerçek belirsizliktir**.

**Tekrarlı metin tavanı [ÖL].** Normalleştirilmiş metni fit'te tekrar eden kayıtlarda en iyi metin-yalnız karar, grubun
çoğunluk etiketidir. Bu kayıtlar Nötr'ün %9,3'üdür ve çoğunluk oyu bunların yalnız **%21,6**'sını Nötr bulabilir (Olumlu
%99,6).

**Varsayım:** Bu bir genel üst sınır **değildir**. Yalnız tekrar eden kısa metinlere uygulanır; G37'deki "birebir aynı
metin" sınırını genişletir.

**Önerilen inceleme kategorileri** (hüküm değil; bayraklı Nötr kayıtlarında):

| Kategori | Kayıt |
|---|---:|
| Belirsiz / insan gerekli | 456 |
| Yetersiz bilgi | 283 |
| Dilsel belirsizlik | 174 |
| Olası etiketleme tutarsızlığı | 82 |
| Olası model hatası | 77 |

**Etiket düzeltme deneyi hazırlandı, ETKİNLEŞTİRİLMEDİ (onay gerekir).** Önerilen tasarım:

- yalnız fit'teki, insan tarafından incelenmiş kayıtlar düzeltilir;
- dev ve val değişmez;
- tek faktör karşılaştırması yapılır.

---

## 8. İnsan doğrulama protokolü (G64)

**Özgün 60 kayıtlık protokol ve aracı değiştirilmedi** (`start_insan_inceleme.bat`, port 8502).

**Yeni araç:** `start_veri_odakli_etiketleme.bat` (port 8503, `app/annotation_main.py`).

**Kör aşama:** etiketleyici yalnız ürün adını ve metni görür. Yıldız, özgün etiket, model tahmini ve önerilen kategori
kuyruk bitene kadar gizlidir; bu birim testle doğrulanır.

**Alanlar:**

- dilsel duygu
- algılanan memnuniyet (1–5)
- karışık duygu
- belirsizlik
- yetersiz bilgi
- ironi
- güven (1–5)
- kısa gerekçe

**Kuyruklar** (yalnız fit kayıtları; `reports/manual_review/`, git dışı):

| Kuyruk | Tasarım | Kullanım |
|---|---|---|
| **A_temsili** (150) | yıldız-tabakalı 5 × 30, rastgele | uyum ve yıldız ↔ insan oranı (doğal dağılıma ağırlıklandırılır) |
| **B_hedefli** (300) | CL bayraklı, sınıf başına 100 | yalnız iyileştirme fırsatı; **genel hata oranı için kullanılmaz** |

**Çaba ve değer** (kayıt başına ≈25 sn; GA, p = 0,5 en kötü durum):

| Kayıt | Süre | Oran %95 GA ± | Değer |
|---:|---:|---:|---|
| 60 | ≈35 dk | 0,13 | yalnız pilot |
| 150 | ≈70 dk | 0,08 | yıldız ↔ insan uyumu tahmini (A) |
| 300 | ≈135 dk | 0,06 | + 3★ alt grubunda anlamlı oran |
| 500 | ≈220 dk | 0,04 | etiket düzeltme deneyi için yeterli tohum |

**İkinci etiketleyici.** Aynı kuyruğu farklı adla etiketler. `insan.agreement` Cohen κ'yı hesaplar. Önerilen eşik:
κ ≥ 0,6 olmadan insan etiketi model değerlendirmesinde kullanılmamalıdır.

**Hiçbir insan etiketi üretilmedi, benzetilmedi ve modele eklenmedi.**

---

## 9. Bağlam ve özellik mühendisliği sonuçları (G65)

Kaynak: `g67_tarama_ozeti.json`. Değerler dev Macro-F1, çapraz uydurmalı ofsetle.

| Deney | dev Macro-F1 | Nötr F1 | Yorum |
|---|---:|---:|---|
| Yalnız ürün adı (tanı tabanı) | 0,413 | 0,127 | ürün kalitesi sinyali zayıf (çoğunluk tabanı 0,315) |
| Yorum (P2) | 0,656 | 0,329 | referans |
| Yorum + ürün adı | **0,648** | 0,329 | **−0,008** |
| Ürün-ayrık iç bölüm: yorum | 0,668 | 0,375 | görülmemiş ürünler |
| Ürün-ayrık iç bölüm: yorum + ürün | 0,659 | 0,362 | **−0,009** |
| Yorum + 13 dilsel özellik | 0,651 | 0,348 | −0,005 |

**Yorum [ÖL].** Ürün bağlamı Nötr'e katkı vermiyor. Ürün başına Nötr oranı dar bir aralıkta (en fazla %18); Olumsuz oranı
ise %0–37 arasında değişiyor.

Ürün bağlamı ayrı bir görev tanımıdır. Validation'da yığına eklendiğinde de kazanç yok (0,6990 ile 0,6999).

Yıldız ya da yıldızdan türetilmiş ürün istatistiği **hiçbir modelde girdi değildir**.

---

## 10. Sınıf dengesizliği analizi (G66)

**Etkin örnek sayısı ve tekrar (G56 §4–5) [ÖL].** Dengeleme yeni Nötr bilgisi eklemez. Benzersiz Nötr hep 3.249'dur;
60/20/20 örneklemede her Nötr kaydı 12 kez, tam dengede 21 kez görülür. Ağırlıklar T02 ile birebir doğrulandı.

**G57'de görülen davranış [ÖL].**

- K2'nin fit izleme Nötr F1'i 0,41 → 0,69'a çıkarken dev Nötr F1'i 0,35–0,40'ta kaldı. Açık 0,06'dan 0,31'e büyüdü.
- Model azınlık sınıfını ezberliyor ama genelleyemiyor.
- Bu, ezberin değil **etiket belirsizliğinin** imzasıdır: fit'te 0,69'a ulaşan ayrım dev'e taşınmıyor.

**Karar sınırı [ÖL].** G56 oracle ofset tavanı +0,004. Seçici tahmin (§11) Nötr'ü ilk reddediyor. Nötr kesinlik–duyarlılık
dengesi her modelde P ≈ 0,34–0,37 / R ≈ 0,42–0,49 bandında.

**Yeniden önerilmeyenler:** focal, LDAM, Balanced Softmax, agresif örnekleme, eşik araması (G37/G56'da başarısız).
Sentetik veri onaysız kullanılmadı.

---

## 11. Tamamlanan yerel deneyler (G67)

Toplam yerel model eğitimi **≈15 dk CPU** (bütçe 180 dk). Kalan bütçe kullanılmadı: hiçbir yön gürültü eşiğini aşmadı.
Tekrarlayan eğitimle bütçeyi doldurmak bilimsel değer üretmezdi.

| Grup | Deney sayısı | Çıktı |
|---|---:|---|
| Düzenlileştirme (C) | 4 | `deney_kaydi.jsonl` |
| Ön işleme görünümleri | 12 | `g67_tarama_ozeti.json` |
| Ürün bağlamı | 4 | aynı |
| Dilsel özellikler | 1 | aynı |
| Gürültü-farkında ağırlık | 4 | `g63_etiket_kalitesi.json` |
| Birleştirme (eğitimsiz, kayıtlı çıktılar) | 3 tur × 17 varyant | `g67_birlestirme*.json` |
| Seçici tahmin | 8 kapsama | `g67_baglam_secici.json` |

---

## 12. İstatistiksel karşılaştırmalar

Validation, dev'de uydurulan karar kuralıyla **bir kez** ölçüldü. Karşılaştırma eşleştirilmiş grup bootstrap'iyle
(2.000 tekrar, metin grubu korunarak) yapıldı; Holm düzeltmesi uygulandı. Grafik: `grafikler/g70_aday_karsilastirma.png`.

| Model | Macro-F1 | Olumsuz | Nötr | Olumlu | Δ T02 | %95 GA |
|---|---:|---:|---:|---:|---:|---|
| T02 | 0,6938 | 0,710 | 0,405 | 0,966 | — | — |
| G21-R43 | 0,6956 | 0,713 | 0,406 | 0,967 | +0,002 | −0,008 … +0,011 |
| K2 (BERTurk + TAPT) | 0,6892 | 0,714 | 0,388 | 0,966 | −0,005 | −0,015 … +0,006 |
| K3 (XLM-R large) | 0,6815 | 0,702 | 0,383 | 0,959 | −0,012 | −0,024 … −0,000 |
| K1b (Qwen3-0,6B LoRA) | 0,6481 | 0,668 | 0,315 | 0,961 | −0,046 | −0,061 … −0,032 |
| Ortalama T02 + K2 + K3 + K1b | 0,6972 | **0,735** | 0,390 | 0,967 | +0,003 | −0,006 … +0,013 |
| **Yığın (8 + MT5 + TF-IDF)** | **0,6999** | 0,731 | 0,402 | 0,967 | +0,006 | −0,004 … +0,016 |
| Yığın + ürün bağlamı | 0,6990 | 0,732 | 0,397 | 0,968 | +0,005 | −0,005 … +0,016 |
| Sıralı karar (beklenen yıldız) | 0,6839 | 0,716 | 0,370 | 0,966 | −0,010 | −0,022 … +0,001 |

- Hiçbir karşılaştırma Holm sonrası anlamlı değil (p = 1,0).
- Olumsuz F1'deki +0,02–0,025 artış birleştirmelerde tutarlı, ancak Macro-F1'e anlamlı biçimde yansımıyor.

**Seçici tahmin [ÖL].** Genel güven eşiğiyle kapsama 0,94'e indiğinde Nötr kayıtlarının %43'ü reddediliyor. Kabul edilen
kayıtlarda Macro-F1 0,700'den 0,661'e düşüyor; kapsama 0,89'da Nötr F1 0'a iniyor. Nötr hiçbir zaman yüksek güvenli
değildir.

---

## 13. Başarısız yaklaşımlar ve nedenleri

| Yaklaşım | Sonuç | Neden |
|---|---|---|
| Daha büyük / farklı ön eğitimli model (XLM-R large, Qwen3) | −0,012 / −0,046 | Darboğaz dil anlama değil; aynı belirsiz bölge |
| TAPT + emoji sözlüğü | −0,005 | Etkilenen kayıt payı küçük (%1–2) |
| Ön işleme görünümleri | ≤ +0,008 (dev) | Bilgi kaybı zaten küçük |
| Ürün bağlamı | −0,008 / −0,009 | Nötr oranı ürünler arasında az değişiyor |
| Dilsel özellikler | −0,005 | TF-IDF zaten olumsuzlama ve bağlaç n-gram'larını içeriyor |
| CL gürültü ağırlığı | ±0,002 | Bayrakların çoğu gerçek belirsizlik; sinyali azaltıyor |
| Sıralı karar | −0,010 | 2★/3★/4★ metinde ayrışmıyor |
| Seçici tahmin | Macro-F1 düşüyor | Nötr düşük güvenli bölgede |

---

## 14. Kalan sınırlılıklar

- Validation daha önce defalarca incelendi; buradaki tüm sayılar **geliştirme sonucudur**.
- Literatür matrisi arama özeti düzeyindedir; tam metinler okunmadı.
- Qwen3-1.7B'nin elenme mekanizması günlük kaybı nedeniyle doğrudan doğrulanamadı. Düzeltilmiş denetimle yeniden
  koşturulmadı; GPU yok.
- TF-IDF taraması transformer davranışının vekilidir.
- İnsan etiketi olmadan, yıldız etiketinin "doğru" olduğu payı ölçülemez. Kuyruk A bu boşluğu doldurmak için
  tasarlandı.

---

## 15. Daha fazla eğitimi destekleyen ve reddeden kanıtlar (G68 / G69)

**Reddeden [ÖL]:**

- Üç mimari aile, TAPT, LoRA ve 8 modellik yığın aynı bantta kaldı (0,68–0,70).
- Hataların büyük kısmı ortak: herhangi-biri-doğru Nötr duyarlılığı 0,68–0,72; tekil modeller 0,34–0,51.
- Taramada eşiği aşan tek bir veri ya da ön işleme sinyali yok.

**Destekleyen:** yok.

**Karar:** G68'in "en çok üç aday, her biri gösterilmiş bir soruna ve makul bir mekanizmaya dayanmalı" ölçütünü
karşılayan aday **bulunmadı**. Bu nedenle **notebook 08 hazırlanmadı**. Hedefi tutturmak için yeni bir uzun eğitim
planı üretmek protokole aykırı olurdu.

---

## 16. Önerilen yöntemlerin beklenen faydası ve belirsizliği

| Yöntem | Beklenen etki | Belirsizlik | Onay |
|---|---|---|---|
| Yığını dağıtmak (T02 yerine) | +0,006 (anlamsız); 9 model, çıkarım ≈9× | yüksek | gerekir; **önerilmez** |
| Kuyruk A insan etiketlemesi (150) | Yıldız ↔ insan uyum oranı; tavanın doğrudan ölçümü | orta | gerekmez (sahibin emeği) |
| Kuyruk B'den eğitim etiketi düzeltme | küçük–orta [HİP] | yüksek | **gerekir** |
| Görevi "dilsel duygu"ya taşımak (insan etiketli değerlendirme kümesi) | Nötr F1'de büyük artış olası [HİP] | yüksek; maliyet ≥ 500 etiket | **gerekir** |

---

## 17. 0,85 Macro-F1'e yaklaşmak için gerekenler

1. **Değerlendirme hedefinin yeniden tanımı.** Nötr = 3★ yerine insanın "dilsel duygu" etiketi kullanılmalı. Literatürdeki
   0,85–0,92 sonuçları bu türden etiketlerle elde ediliyor.
2. **Yeterli insan etiketi.** Uyum için en az 150, düzeltme deneyi için ≈500 kayıt; κ ≥ 0,6.
3. **Yalnız bundan sonra model:** mevcut T02/K2 temsilleri bu yeni etiketle yeniden değerlendirilir ya da hafif bir
   başlıkla uyarlanır.

**Gerekmeyenler:** daha büyük model, daha uzun eğitim, daha fazla ön işleme. Bunların hepsi ölçüldü.

---

## 18. Özgün görev tanımı bu gereksinimlere izin veriyor mu?

**Hayır.** Özgün görev, yıldızdan türetilmiş memnuniyet etiketini metinden tahmin etmektir. Bu görevde:

- 3★ yorumların üçte biri karışık duygu taşır;
- tekrar eden kısa metinlerin çoğunluğu 4–5★ alır;
- aynı metin farklı yıldızlar alabilir.

Bu üç olgu ölçülmüştür ve metin-yalnız bir modelin aşamayacağı bir belirsizlik yaratır.

Görev tanımını değiştirmek, insan etiketi kullanmak ve etiket düzeltmek **sahibin onayına** bağlıdır. Bu çalışma
bunların hiçbirini yapmadı.

---

## 19. Sahibin hemen yapması gerekenler

1. Bu raporu ve uygulamadaki **Model Laboratuvarı → Araştırma (G37–G70)** sekmesini inceleyin.
2. **Karar 1 — görev tanımı.** Özgün yıldız görevi (T02, test 0,677) mi korunacak, yoksa insan etiketli dilsel duygu
   değerlendirmesi mi eklenecek?
3. **Eklenecekse:** `start_veri_odakli_etiketleme.bat` ile **Kuyruk A**'yı (150 kayıt, ≈70 dk) etiketleyin. Mümkünse
   ikinci bir kişi aynı kuyruğu ayrı adla etiketlesin.
4. **Karar 2 — eğitim verisi.** Kuyruk B incelemesine dayalı eğitim etiketi düzeltme deneyi açılsın mı?
5. Akademik raporda bu belgedeki §1, §12, §15 ve §18 doğrudan kanıt olarak kullanılabilir (grafikler
   `reports/data_centric_research/grafikler/`).
6. Notebook 07'yi yeniden koşturmak **gerekmez**. Koşturulursa düzeltilmiş paket (`1f8c504d…`) kullanılır.

---

## 20. Yeniden üretilebilirlik ve bütünlük denetimleri

**Komutlar:**

```text
python scripts/g59_g57_kurtarma.py          # G57 tablosunun yeniden üretimi (ara paketler içe aktarılmış olmalı)
python scripts/g61_veri_adli_inceleme.py
python scripts/g67_tarama.py                # ≈12 dk CPU
python scripts/g63_etiket_kalitesi.py       # ≈5 dk CPU; kuyrukları üretir
python scripts/g67_birlestirme.py
python scripts/g67_baglam_birlestirme.py
python scripts/g70_ozet_ve_grafikler.py
python scripts/g70_butunluk.py              # 14/14
```

**Bütünlük** (`g70_butunluk.json`): 14/14 denetim geçti.

- T02 paketindeki tüm dosyalar kayıt defteri SHA-256'larıyla eşleşiyor.
- Ham ve işlenmiş veri SHA-256'ları değişmedi.
- Bölüm sayıları 74.409 / 15.949 / 15.946.
- Dondurulmuş G37 paketi değişmedi.
- Korunan izlenen yollar (defter 06, `lab/`, `research/`, ETL/bölümleme/ön işleme, çıkarım, ana uygulama, nihai test ve
  seçim raporları) başlangıç etiketinden beri farksız.

**Testler.** Tam takım: **401 test geçti** (G58 başlangıcında 378; +3 G59 regresyon, +20 veri odaklı katman).

**Tarayıcı kabulü** (`reports/final_evidence/uygulama/g70_tarayici_kabul.json`, güncel kodla ayrı bir sunucuda):

- 6 sayfa, 26 senaryo, 5 genişlik
- 0 istisna kutusu, 0 yatay taşan sayfa
- Dar ekrandaki iç taşan öğe sayıları G52 tabanıyla birebir aynı (önceden var olan durum)

**Ortam.** `peft 0.18.1` ve `accelerate 1.16.0` (G57). cleanlab denendi ve NumPy'yi düşürdüğü için kaldırıldı; ortam
`requirements.txt` ile birebir eşleştiği doğrulandı.
