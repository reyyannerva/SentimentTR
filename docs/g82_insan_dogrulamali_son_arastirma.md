# G82 — İnsan doğrulaması temelli son performans iyileştirme araştırması

Tarih: 14 Aralık 2026 · Dal: `g17-iyilestirme` · Betik: `scripts/g82_son_arastirma.py` · Sonuçlar:
`reports/final_evidence/g82_son_arastirma.json` · Grafik: `reports/figures/final_g82/g82_t02_farklari.png`

## 1. Özet

G81'in 60 kayıtlık insan doğrulaması bulgularını eğitim stratejilerine çevirdim. 7 aday yöntemi 224 deneylik envanterle
karşılaştırdım. Daha önce denenmemiş iki aile için 11 CPU pilotu çalıştırdım:

- **A ailesi:** M9'dan (9 öğretmen) donmuş T02 temsiline bilgi damıtma.
- **B ailesi:** Cümle ve karşıtlık bağlacı düzeyinde duygu birleştirme.

**Sonuç:** Hiçbir aday T02'yi anlamlı biçimde geçmedi.

| | Validation Macro-F1 | T02'ye fark [%95 GA] | Holm p |
|---|---|---|---|
| T02 (referans) | 0,6938 | — | — |
| M9 (öğretmen, 9 model) | 0,7004 | +0,0067 [−0,003; 0,016] (G73) | 0,85 (G73) |
| En iyi damıtma öğrencisi (A2) | 0,6927 | −0,0011 [−0,009; 0,006] | 1,00 |
| En iyi parça birleştirme (B2, M9 + parça) | 0,6994 | +0,0057 [−0,005; 0,017] | 1,00 |

**Karar:** T02 korunur. Yeni GPU eğitimi önerilmez. Toplam yerel hesaplama ≈ 16 dakika; 60 dakikalık bütçenin altında.

## 2. G81 düzeltmesi: "Nötr F1 ≥ 0,80 hedefine ulaşılamaz"

G81'de B3 satırı "Desteklendi" olarak işaretlenmişti. Bu yanlıştı; iki nedeni var:

1. **60 kayıt matematiksel bir üst sınır kanıtlamaz.** Yıldız başına 12 kayıtla Wilson GA'ları ±0,2–0,3 genişliğindedir.
2. **Mantık hatası.** 0,80 hedefi, modelin **yıldız etiketine** göre Nötr F1'idir. Yıldız etiketinin **insana** göre
   aldığı F1 (0,29) bu hedefi sınırlamaz. İkisi farklı referanslara göre ölçülür.

G74'teki "aritmetik olarak ulaşılamaz" ifadesi de koşullu bir hesaptı (Olumlu → Nötr kayma oranı aynı kalırsa). Kayma
oranını düşüren bir model bu hesabın dışında kalır.

**Düzeltilen belgeler:**

- `docs/g81_etiketleme_analizi_ve_nihai_kapanis.md` §6: B3 → "Bu veriyle sınanamaz".
- `docs/g71_g80_final_optimizasyon_ve_teknik_kapanis.md` §5 ve `bilimsel_bulgular_ve_sinirlamalar.md` bulgu 3:
  "mevcut hata profiliyle ulaşmak güçtür; kanıtlanmış üst sınır değildir".
- `README.md` "Bilinen sınırlamalar": "≈0,70 üstüne çıkmak … gerektirir" → "gözlenen plato; kanıtlanmış üst sınır
  değil".

## 3. İnsan doğrulaması kontrolü

### 3.1 Tutarlılık uyarıları

Etiketler değiştirilmedi. Yorum metinleri burada birebir alıntılanmaz.

| # | Yıldız | Dilsel duygu | Memnuniyet | Karışık işareti | Güven | Gerekçe | Gözlem |
|---|---|---|---|---|---|---|---|
| 13 | 2★ | Olumsuz | 1 | 0 | 3 | "Açıkça memnuniyet ifadesi." | Yorum bir giyim ürününün küçük gelip yeterince kapatmadığını söylüyor. Etiket ve memnuniyet puanı metinle tutarlı; gerekçe ters yönde. Büyük olasılıkla gerekçede "memnuniyetsizlik" kastedildi |
| 10 | 3★ | Olumsuz | 3 | 0 | 2 | "Hem beğeni hem şikâyet içeriyor." | Yorum bir parfümün kokusunu beğeniyor, kalıcılık ve yayılımdan şikâyet ediyor. Gerekçe karışık duygu diyor, ama işaret 0. Dilsel duygu Olumsuz, memnuniyet 3 (orta). İki olası düzeltme var: ya karışık işareti 1, ya da etiket Nötr. Karar değerlendiricinin |

Bu iki uyarının G81 sayılarına etkisi sınırlıdır:

- #13'te değişen tek şey gerekçe metni olurdu.
- #10 Nötr'e çevrilirse yıldız ↔ insan uyumu 44/60 → 45/60 olur (0,733 → 0,750).

### 3.2 Korunan protokol ve sınırlılıklar

- **Seçim protokolü:** A60, fit bölümünden alındı. Önce yıldıza göre tabakalı rastgele 5 × 30 kayıt seçildi (A_temsili,
  tohum 42). A60, bunlardan her yıldız için ilk 12 kayıttır.
- **Sınırlılıklar:**
  - Tek değerlendirici.
  - Bazı kayıtlarda ChatGPT'ye danışıldı; nihai kararları değerlendirici verdi; hangi kayıtlar olduğu kayıtlı değil.
  - Değerlendirici proje sahibi.
- **Kullanım:** A60 etiketleri G82'de hiçbir eğitim hedefine, örnek ağırlığına ya da hiperparametre seçimine girmedi;
  yalnız sonradan teşhis amaçlı karşılaştırıldı. `tests/test_g82.py` eğitim fonksiyonlarının insan etiketi almadığını
  denetler.

### 3.3 G81 bulgularından eğitim stratejilerine

| G81 bulgusu | Önerilen strateji | Durum |
|---|---|---|
| İnsan-Nötr kayıtların %67'si karışık duygu; 4★ uyuşmazlıkları çekinceli | Cümle / karşıtlık parçası düzeyinde duygu birleştirme | **G82 B ailesi: denendi, başarısız** |
| Model yıldızdan ayrıldığında insan çoğunlukla modelle aynı (OOF LR 10/20) | Model görüşünü yumuşak hedefle aktarma (damıtma) | **G82 A ailesi: denendi, başarısız** |
| 3★ etiketleri insanla %25 uyuştu | Yıldıza göre örnek ağırlığı (3★ düşük) | **Çalıştırılmadı.** 3★ ≈ Nötr sınıfı; 3★'ın ağırlığını düşürmek Nötr sınıf ağırlığını düşürmektir. Bu, G37 B/C aileleri ve G56 ile zaten taranmış sınıf ağırlığı eksenidir. Ayrıca 12 kayıttan ağırlık tahmini aşırı gürültülüdür |
| İroni ve yetersiz bilgi nadir | Bu hedefler için yardımcı görev | Önceliksiz (veri desteklemiyor) |

## 4. Yöntem envanteri: daha önce denendi mi?

224 deneylik `tum_deneyler_envanteri.csv` ve kod tabanı tarandı.

| Yöntem | Önceden | G82 kararı |
|---|---|---|
| İnsan bilgisiyle gürültü farkındalıklı örnek ağırlığı | Gürültü ağırlığı **denendi**: G37 I02/I04/I05, G56-05, G63 işaret ağırlıkları, G73 M7; hepsi başarısız. "İnsan bilgisiyle" sürümü yok | **Çalıştırılmadı.** 60 kayıt güvenilir bir ağırlık modeli desteklemez (§6). Yıldıza göre ağırlık, sınıf ağırlığının tekrarıdır (§3.3) |
| Bilgi damıtma, çok öğretmenli damıtma | **Hiç denenmedi** (envanterde "distil" yok) | **Denendi** (A2, A3, A4, A7; M9 zaten 9 öğretmenin yığını) |
| Sınıf duyarlı damıtma | **Hiç denenmedi** | **Denendi** (A5: yumuşak bilgi yalnız Nötr sınırındaki kayıtlarda) |
| Cümle / ifade düzeyinde duygu birleştirme | **Hiç denenmedi** | **Denendi** (B1, B2) |
| Karşıtlık bağlacına duyarlı temsil öğrenmesi | Kısmen: karşıtlık **sayım özelliği** TF-IDF'e (G67 D_P2_dilsel) ve yığına (G73 M2) eklendi; ikisi de başarısız. G37 H ailesi "karşıtlıklı öğrenme" (SupCon) farklı bir yöntemdir | Kodlayıcıyı yeniden eğitmek GPU ister. Çıkarım zamanı karşılığı B ailesidir; başarısız olduğu için GPU sürümü önerilmez |
| Karışık duygu / belirsizlik odaklı yardımcı hedef | Kısmen: G21-MT, G37 G01–G06 (yıldız yardımcı hedefleri), G37 G03 (belirsizlik ağırlığı) | **Çalıştırılmadı.** Karışık duygu etiketi yalnız 60 kayıtta var (10 karışık). Vekil etiket (parça kutup çatışması) B ailesinde bilgi taşımadı |
| Güvenilirliğe göre kontrollü yumuşak hedef | **Denendi:** G37 I01/I03, G63 öz-güven yumuşak, G73 M8; hepsi başarısız | Damıtma bağlamında A4 (sert+yumuşak) ve A5 olarak yeniden sınandı; başarısız |

## 5. Bilgi damıtma fizibilitesi

### 5.1 Öğretmen artefaktları

| Bölüm | Mevcut öğretmen tahmini |
|---|---|
| dev (7.441) | 9 üyenin log-olasılıkları + M9 çapraz uydurulmuş olasılığı (`artifacts/evaluation/datacentric/g73_M9_dev.npy`) |
| validation (15.949) | 9 üye + M9 |
| fit (66.968) | **Yalnız** T02 logitleri ve 768 boyutlu pooler temsili (örneklem-içi) ve OOF TF-IDF+LR (`oof_fit_P2_C0.25.npy`) |

Diğer 8 öğretmenin fit üzerinde tahmini **yok**. Olsa bile örneklem-içi olurdu: öğretmen bu kayıtlarla eğitildi, yani
tahmini ezberlenmiş etikete yakındır. Fit için sızıntısız öğretmen tahmini, her öğretmenin k-kat çapraz uydurmayla
yeniden eğitilmesini gerektirir. 5 kat × 8 transformer, yaklaşık 40 GPU eğitimi demektir; XLM-R large ve Qwen
dahil, kabaca 8–12 saat T4.

### 5.2 Uygulanan pilot (sızıntısız)

- **Öğrenci:** Donmuş T02 temsili üzerinde yeni bir başlık; çıkarım maliyeti T02 ile aynı.
- **Eğitim verisi:** Fit sert etiketle. Dev'e M9 yumuşak hedefleri.
- **Değerlendirme:** Dev 5 katlı; tahmin edilen kat öğrenci eğitiminden çıkarıldı. Validation etiketi hiçbir zaman
  hedef olmadı.
- **Kontroller:**
  - A0: yalnız fit.
  - A1: fit + dev sert. Damıtma etkisini "daha fazla veri" etkisinden ayırır.
  - A6: MLP kapasitesi.

| Aday | Dev çapraz uydurma | Val Macro-F1 | Val Nötr F1 | Nötr P / R | T02'ye fark [%95 GA] |
|---|---|---|---|---|---|
| A0 kontrol: fit, sert | 0,6799 | 0,6880 | 0,403 | 0,337 / 0,503 | −0,0057 [−0,012; 0,001] |
| A1 kontrol: fit + dev, sert | 0,6827 | 0,6903 | 0,399 | 0,335 / 0,493 | −0,0034 [−0,010; 0,004] |
| A2 damıtma: M9 yumuşak hedef | 0,6809 | **0,6927** | 0,398 | 0,351 / 0,459 | −0,0011 [−0,009; 0,006] |
| A3 damıtma: yumuşatılmış (T = 2) | 0,6804 | 0,6907 | 0,388 | 0,378 / 0,399 | −0,0030 [−0,012; 0,005] |
| A4 damıtma: sert + yumuşak | 0,6776 | 0,6905 | 0,402 | 0,342 / 0,487 | −0,0033 [−0,010; 0,003] |
| A5 sınıf duyarlı damıtma | **0,6863** | 0,6909 | 0,399 | 0,336 / 0,491 | −0,0029 [−0,009; 0,004] |
| A6 kontrol: MLP, sert | 0,6815 | 0,6865 | 0,392 | 0,352 / 0,441 | −0,0073 [−0,015; −0,000] |
| A7 damıtma: MLP öğrenci | 0,6772 | 0,6871 | 0,387 | 0,352 / 0,429 | −0,0067 [−0,014; 0,000] |

**Yorum:**

- **Damıtma kazancı yok.** A2, A1'e göre +0,0024. Bu fark, kontrollerin kendi aralarındaki farktan küçük. A2 ile M9
  arasındaki fark −0,0078 [−0,017; 0,002]: öğrenci, öğretmenin T02'ye göre kazancının hiçbirini korumadı.
- **Neden:**
  - Diğer 8 öğretmenin bilgisi T02 temsilinde doğrusal olarak okunamıyor. MLP öğrenci (A7) de taklit edemedi, aksine
    düştü.
  - Yumuşak hedef yalnız 7.441 kayıtta var; eğitim verisinin %10'u.
- **Öğretmen hatasının aktarımı gözlendi.**
  - M9'un Nötr recall'u (0,457) T02'den (0,491) düşük. Damıtılan öğrenciler bu özelliği devraldı: A2 0,459, A3 0,399.
  - Yumuşatma (T = 2) Nötr olasılığını Olumlu'ya dağıtarak recall'u daha da düşürdü.
  - 9 modelin ortak kör noktası, damıtmayla düzelmez, kopyalanır (G72: Nötr'ün %31,7'sini hiçbir model bulamıyor).
- **Azınlık sınıfına özel damıtma (A5)** dev'de en iyisiydi (0,6863), ancak validation'da kontrol A1'den ayrılmadı. Dev
  sıralaması validation'a taşınmadı. Bu, tekrar tekrar kullanılan dev/validation üzerinde seçim gürültüsünün tipik bir
  örneğidir.

### 5.3 Tam (GPU) damıtma değer mi?

Değmez. Öğretmenin kendisi (M9) T02'yi yalnız +0,0067 [−0,003; 0,016] geçiyor; fark anlamsız. Bir öğrenci
öğretmenin kazancının ancak bir kısmını korur. Beklenen kazanç ≤ +0,007'dir ve validation gürültüsü (GA genişliği
≈ ±0,01) içinde kalır. 8–12 saatlik GPU maliyeti ölçülebilir bir hipotezle desteklenmiyor. Envantere "RED-6:
araştırıldı, uygulanmadı" olarak işlendi.

## 6. Parça düzeyi duygu birleştirme (B ailesi)

**Yöntem:**

- **Bölütleme:** Metin cümle sonlarından ve karşıtlık bağlaçlarından bölündü (ama, fakat, ancak, lakin, ne var ki,
  yine de, gerçi, oysa, halbuki, buna rağmen, "-e rağmen").
- **Puanlama:** Her parça dağıtımdaki T02 ile **yalnız çıkarımla** puanlandı. Dev'de 4.799, validation'da 10.718 parça;
  CPU'da 3,3 dakika.
- **Hizalama denetimi:** A60'ın tam metin logitleri, kayıtlı fit logitleriyle en fazla 1,3·10⁻⁶ farklı.
- **Özellikler (etiket kullanmaz):**
  - ilk ve son parçanın log-olasılığı;
  - sınıf başına en yüksek ve en düşük parça olasılığı;
  - kutup çatışması (en olumsuz parça × en olumlu parça);
  - ilk ve son parça farklı mı;
  - parça sayısı.

| Aday | Dev çapraz uydurma | Val Macro-F1 | Val Nötr F1 | Karşılaştırma [%95 GA] |
|---|---|---|---|---|
| B0 kontrol: T02 yeniden kalibrasyon | 0,6833 | 0,6923 | 0,408 | T02'ye −0,0015 [−0,006; 0,003] |
| B1 T02 + parça özellikleri | 0,6827 | 0,6916 | 0,405 | T02'ye −0,0022 [−0,008; 0,004]; B0'a −0,0007 |
| B2 M9 + parça özellikleri | 0,6975 | 0,6994 | 0,404 | T02'ye +0,0057 [−0,005; 0,017]; **M9'a −0,0010** [−0,008; 0,006] |

**Hedef dilim teşhisi** (validation; seçimde kullanılmadı):

| Dilim | n | Nötr payı | T02 Macro-F1 / Nötr F1 | B1 Macro-F1 / Nötr F1 |
|---|---|---|---|---|
| Çok parçalı kayıtlar | 3.915 | %7,6 | 0,689 / 0,415 | 0,684 / 0,426 |
| Kutup çatışması ≥ 0,25 | 684 | %14,0 | 0,645 / 0,424 | 0,637 / 0,439 |

**Yorum:**

- Parça özellikleri, hipotezin hedeflediği dilimde bile Macro-F1'i artırmadı. Nötr F1'deki küçük artış (+0,01–0,015),
  diğer sınıflardaki kayıpla dengelendi.
- T02 tam metni zaten bağlamla birlikte okuyor. Aynı modelin parça puanları yeni bilgi değil, aynı bilginin parçalanmış
  hâli.
- Kutup çatışması olan kayıtların yalnız %14'ü Nötr etiketli; geri kalanı Olumsuz ya da Olumlu. Yani T02'nin parça
  puanlarına göre karışık görünen yorumların çoğu yıldızda bir uca konmuş. Bu yüzden "çatışma → Nötr" kuralı yıldız etiketiyle uyuşmuyor.

## 7. A60 ile teşhis karşılaştırması

A60 eğitimde kullanılmadı. A60 fit bölümünde olduğu için T02 ve A ailesi için örneklem-içidir; n = 60. Karar
kuralı: G73 protokolündeki dev ofsetleri. G81'de ise dağıtımdaki servis karar kuralı kullanılmıştı; T02 uyumunun
0,817'den 0,750'ye inmesinin nedeni bu fark.

| Model | İnsanla uyum | κ | Macro-F1 |
|---|---|---|---|
| Yıldız etiketi | 0,733 | 0,577 | 0,648 |
| T02 (dev ofsetli) | 0,750 | 0,615 | 0,696 |
| A2 damıtma | 0,833 | 0,734 | 0,768 |
| B1 parça birleştirme | 0,800 | 0,690 | 0,751 |

A2'nin T02'ye üstünlüğü 60 kayıtta yalnız 5 kayıtlık fark. Paired karşılaştırmada anlamlılık için çok küçük; yalnız
ileride sınanacak bir ipucu.

**Dikkat:** Resmî metrikte (yıldız etiketine göre) A2, T02'den kötü. İnsan etiketiyle uyum artarken yıldız etiketiyle
uyum düşebilir. Bu, G81'in "yıldız ≠ metin" bulgusunun beklenen sonucudur.

## 8. Ek insan etiketlemesi: ne kadar ve ne için?

Değerlendirici hızı (G81): 60 kayıt ≈ 27 dakika, yani kayıt başına ≈ 27 saniye.

| Amaç | Gerekli kayıt | Süre (molasız) | Seçim yöntemi | Beklenen katkı |
|---|---|---|---|---|
| Yıldız başına etiket gürültüsü oranı, ±0,10 kesinlik | 1★/5★: ~40; 2★/3★/4★: ~100; **toplam ≈ 380** | ≈ 2,9 saat | **Validation**'dan yıldıza göre tabakalı rastgele örnek, kör arayüz; A60 ile örtüşmesiz | Gürültü oranının güvenilir tahmini. Raporun "etiket gürültüsü" bölümünü nicel olarak sağlamlaştırır |
| İkinci değerlendirici ile κ, ±0,10 | ≈ 170 ortak kayıt | ≈ 1,3 saat (ikinci kişi) | Yukarıdaki örneğin alt kümesi | Etiketin güvenilirliği; tek değerlendirici sınırlılığını kaldırır |
| İki modeli insana göre karşılaştırmak (3 puanlık uyum farkı, güç 0,8) | ≈ 870 | ≈ 6,5 saat | Validation'dan, modellerin ayrıştığı kayıtlar ağırlıklı | T02 ile bir aday arasında insan-referanslı anlamlı karar |
| Güvenilir alt kümeyle gürültü düzeltmeli eğitim (ör. Gold Loss Correction) | Fit'in %1–5'i: ≈ 670–3.300 | ≈ 5–25 saat | Fit'ten tabakalı rastgele | Model insan duygusuna yaklaşır. **Resmî metriği (yıldız etiketi) büyük olasılıkla artırmaz** |

**Hesap:** Oran için n = z²·p(1−p)/0,1², p = 0,5 → 97; p = 0,1 → 35. κ için p_o = 0,8 ve p_e = 0,4 varsayıldı.
Karşılaştırma için McNemar, uyuşmazlık %10, fark 0,03.

**Öneri:**

- Performans için ek etiketleme **gerekli değil**.
- Etiketleme yapılacaksa amaç **ölçüm geçerliliği** olmalı: ≈ 380 validation kaydı ve ≈ 170'lik ikinci değerlendirici
  örtüşmesi.
- Değerlendirici bu kez yapay zekâya danışmamalı, ya da danıştığı kayıtları işaretlemeli. Ancak o zaman çalışma "kör,
  bağımsız insan etiketlemesi" olarak tanımlanabilir.

## 9. İstatistiksel güvenilirlik

- **Holm düzeltmesi:** 11 adayın tamamı T02'ye karşı test edildi; Holm p = 1,00, hiçbiri terfi ölçütünü geçmedi.
- **Güven aralıkları:** Yalnız A6'nın GA'sı 0'ın altında kaldı (−0,0073 [−0,015; −0,0003]); anlamlı kötüleşme.
  Diğerlerinin GA'sı 0'ı kapsıyor.
- **Seçim yanlılığı:** Validation, G21'den bu yana yüzlerce aday için kullanıldı. Küçük pozitif farklar (B2 +0,006)
  çoklu denemenin beklenen gürültüsüdür. Dev'de ikinci olan A5, validation'da 5. sıraya düştü; dev sıralaması
  validation'a yalnız kısmen taşındı.
- **Test kümesi** yüklenmedi; hiçbir seçimde kullanılmadı.

## 10. Sorulara cevaplar

| Soru | Cevap |
|---|---|
| G81 bulgularından hareketle modeli iyileştirebilir miyiz? | **Resmî metrikte hayır** (bu kanıtla). G81 bulguları başarımı değil, ölçümün geçerliliğini sorguluyor |
| Daha önce denenmemiş en güçlü yöntem? | Bilgi damıtma ve parça düzeyi birleştirme. İkisi de denendi, kazanç yok |
| Bilgi damıtma uygulanabilir mi? | Teknik olarak evet; sızıntısız CPU sürümü yapıldı. Kazanç sağlamıyor. Tam sürüm ≈ 40 GPU eğitimi ister; beklenen kazanç gürültü içinde |
| Ek insan etiketlemesi başarım artışı sağlar mı? | Resmî metrikte büyük olasılıkla hayır. Ölçüm geçerliliğine katkı sağlar |
| Kaç kayıt ve ne kadar süre? | Ölçüm için ≈ 380 kayıt (≈ 3 saat) + 170 ikinci değerlendirici. Model kararı için ≈ 870 (≈ 6,5 saat) |
| Yeni deneylerin metrikleri? | §5.2 ve §6 tabloları; en iyi val 0,6994 (B2), damıtma 0,6927 (A2); T02 0,6938 |
| Artış istatistiksel olarak güvenilir mi? | Hayır. Holm p = 1,00; GA'lar 0'ı kapsıyor |
| Yeni eğitim yapmalı mıyız? | **Hayır. T02 korunur.** GPU eğitimi önerilmez |

## 11. Teknik kontrol ve dosyalar

**Yeni dosyalar:**

- `scripts/g82_son_arastirma.py`
- `tests/test_g82.py` (6 test)
- `reports/final_evidence/g82_son_arastirma.json`
- `reports/figures/final_g82/g82_t02_farklari.png`
- Ara önbellek, Git dışında: `.tmp/audit/g82/` (parça logitleri)

**Güncellenen dosyalar:**

- `scripts/g79_kanit_paketi.py`: G82 satırları ve RED-6.
- `tum_deneyler_envanteri.csv`: 224 gerçek deney.
- `g79_envanter_ozeti.json`
- `deney_kronolojisi.md`
- `basarisiz_yontemler_ve_nedenleri.md`
- `akademik_kanit_haritasi.md`
- `bilimsel_bulgular_ve_sinirlamalar.md`
- `README.md`
- G81 ve G71–G80 belgelerindeki düzeltmeler.

**Değişmeyenler:** Özgün veri, yıldızlar, sınıf eşlemesi, bölümler, test kümesi, T02 ve önceki deney sonuçları
değişmedi. A60 etiketleri eğitime eklenmedi.

**Doğrulama:** Test ve hash sonuçları için bkz. §12.

## 12. Doğrulama sonuçları

| Denetim | Sonuç |
|---|---|
| Tam pytest | **427 geçti** (6'sı yeni, `tests/test_g82.py`), 3 uyarı |
| Korunan artefakt hashleri (G80 kaydı) | **16/16 eşleşiyor** (T02 ağırlıkları, ham/işlenmiş veri, veritabanı, test değerlendirmesi, zip'ler) |
| `scripts/g70_butunluk.py` | **14/14 denetim geçti** |
| Test kümesi | Yüklenmedi |
| Yeniden üretilebilirlik | Deney koşusu iki kez çalıştırıldı; tüm metrikler birebir aynı |
| Hesaplama | ≈ 16 dk yerel CPU (parça çıkarımı 3,5 dk + iki deney koşusu ≈ 10 dk + envanter) |
