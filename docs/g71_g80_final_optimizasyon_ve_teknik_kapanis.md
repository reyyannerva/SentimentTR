# G71–G80 — Son performans optimizasyonu ve teknik kapanış

**Tarih:** 14 Aralık 2026 · **Dal:** `g17-iyilestirme` · **Başlangıç commit'i:** `3a43661`

**Özet karar:** Dağıtımdaki model **G092-T02 olarak kalır**.

- Bu aşamada 10 üst-düzey birleştirici denendi.
- En iyisi M9 oldu (ölçeksiz yığın + belirsizlik özellikleri): validation Macro-F1 **0,7004**.
- T02'ye fark +0,0067; %95 GA [−0,003; 0,016]; Holm p = 0,85. Fark anlamlı değil.
- 0,85 Macro-F1 ve 0,80 Nötr F1 hedeflerine ulaşılamadı. Bu raporda nedenleri ölçümlerle gösteriliyor.
- Test bölümü bu aşamada **hiç yüklenmedi**.

## 1. Kapsam ve kurallar

**Korunanlar:** Aşağıdakilerin hiçbiri değiştirilmedi:

- veri seti, yıldız puanları, sınıf eşlemesi ve bölmeler;
- T02 ve test artefaktları.

**Yasaklar:** Aşağıdakilerin hiçbiri yapılmadı:

- sentetik veri ya da dış etiketli veri eklemek;
- yıldızı veya yıldız türevlerini girdi olarak kullanmak;
- validation veya test kümesini dengelemek;
- zor kayıtları silmek;
- insan etiketi üretmek;
- push, uzak depo, ücretli servis ya da alt ajan kullanmak.

**Protokol:**

- Temel modeller yalnız fit'te eğitildi; dev onlar için dışarıda tutulmuş bir bölüm.
- Fit'te transformer OOF tahmini olmadığı için üst-öğrenici dev'de eğitildi. Yöntem:
  - grup-ayrık 5 katlı dış çapraz uydurma;
  - hiperparametre seçimi, farklı tuzlanmış iç katlarda;
  - karar ofsetleri dev'de.
- Adaylar yalnız dev skoruyla sıralandı.
- Validation her aday için bir kez ölçüldü. Ölçüt: T02'ye karşı eşleştirilmiş grup bootstrap (2000 tekrar) ve 10
  adaylık aile üzerinde Holm düzeltmesi.

## 2. G71 — Denetim ve başlangıç durumu

**Başlangıç testleri:** 401 geçti.

**Değerler artefaktlardan yeniden doğrulandı:**

- T02 test: Macro-F1 0,677277, Accuracy 0,918349, Macro Recall 0,694069, Nötr F1 0,361739
  (`reports/metrics/final_test_evaluation.json`).
- T02 validation (ofsetli): 0,6938.
- G70 yığını validation: 0,6999 — G73 M0 olarak birebir yeniden üretildi.

**G70 yığınının yapısı:**

- Girdi: 8 transformer (T02, G21-R43, G21-R44, G21-MT, K1b, K2, K2-S43, K3) ve LEX log-olasılıkları + MT5'in 5
  yıldız log-olasılığı. Toplam 32 özellik.
- Meta-model: ölçeksiz çok terimli LR. C, iç katlarda seçildi.
- Sonuç: validation Nötr P/R/F1 0,358 / 0,457 / 0,402.

**G37'nin önceki durumu (`reports/g37_kurtarma/g37_kosu_ozeti.csv`):**

- 54 pilot, 11 tam ve 4 tohum koşusu yapılmıştı; aileler hiyerarşi, yumuşak hedef, müfredat ve sıralı kayıptı.
- Taban düzeyindeki varyantlar bu yüzden **tekrar edilmedi**.
- Yeni olan, ancak üst düzeyde (birden çok modelin çıktısı üzerinde) çalışan yöntemlerdi.

**Korunan artefaktlar:**

- Bütünlük denetimi: 14 denetimin 14'ü geçti; sonuç oturum başındaki kayıtla birebir aynı.
- T02'nin 9 dosyası model kaydıyla eşleşiyor.
- Tam SHA-256 değerleri: `reports/final_evidence/g80_korunan_hashler.json`.

## 3. G72 — Tamamlayıcılık ve hata analizi (`g72_tamamlayicilik.json`)

**Hata örtüşmesi:**

- 9 modelin hata göstergeleri arasındaki korelasyon 0,66–0,85.
- En farklı modeller LEX (TF-IDF) ve K1b (Qwen3-0.6B); ikisi de en zayıf modeller.

**Ortak hata (teşhis amaçlı "kâhin"; gerçek bir model başarımı ya da mutlak üst sınır değildir):**

| Sınıf | Validation'da hiçbir modelin bilemediği pay |
|---|---|
| Olumsuz | %14,5 |
| Nötr | **%31,7** |
| Olumlu | %1,8 |

Ortak hataların yönü belirgin. Bütün modeller yanıldığında:

- Nötr kayıtlar 193 kez Olumlu, 52 kez Olumsuz tahmin ediliyor.
- Olumlu kayıtlar 183 kez Nötr tahmin ediliyor.

**Dilim analizi (dev, Macro-F1):**

| Dilim | Kayıt | Nötr payı | Macro-F1 aralığı |
|---|---|---|---|
| Modeller arası anlaşmazlık | 734 | %23 | 0,46–0,54 |
| Düşük güven (T02 < 0,6) | 177 | %24 | 0,32–0,57 |
| Karşıtlık bağlacı | 928 | %12 | 0,57–0,64 |

- Kısa yorumlarda K2-S43 ve G21-MT, uzun yorumlarda T02 öndeydi.
- Ancak hiçbir dilimde bir model sistematik olarak üstün değildi. Bu, M5 kapılı uzman fikrini destekledi; ölçülen
  kazanç ise küçük kaldı (bkz. §4).

**T02 yanlışken başka bir modelin doğru olduğu Nötr payı:** yalnız %9–20.

## 4. G73–G75 — Yeni üst-düzey yöntemler (`g73_g75_meta.json`)

| Aday | Yenilik | Dev çapraz uydurma | Val Macro-F1 | Nötr P / R / F1 | Δ T02 [%95 GA] | p_holm |
|---|---|---|---|---|---|---|
| **M9** ölçeksiz yığın + 13 belirsizlik/anlaşmazlık özeti | G74 ablasyonundan doğdu | **0,7141** | **0,7004** | 0,360 / 0,457 / 0,403 | +0,0067 [−0,003; 0,016] | 0,85 |
| M0 G70 yığını (referans) | — | 0,7113 | 0,6999 | 0,358 / 0,457 / 0,402 | +0,0061 [−0,004; 0,016] | 0,92 |
| M5 anlaşmazlık kapılı uzmanlar karışımı | evet | 0,7078 | 0,6978 | 0,351 / 0,510 / 0,416 | +0,0040 | 1,00 |
| M4 sınıfa özel kısıtlı logit füzyonu | evet | 0,7022 | 0,6981 | 0,343 / 0,492 / 0,404 | +0,0043 | 1,00 |
| M6 ikili sınır uzmanları + çift birleştirme (Wu-Lin-Weng) | evet | 0,7007 | 0,6950 | 0,329 / 0,493 / 0,395 | +0,0012 | 1,00 |
| M1 yığın + belirsizlik (standartlaştırılmış) | evet | 0,6971 | 0,6987 | 0,360 / 0,474 / 0,409 | +0,0049 | 1,00 |
| M3 sığ gradyan artırma (HistGB) | evet | 0,6952 | 0,6935 | 0,325 / 0,505 / 0,395 | −0,0003 | 1,00 |
| M2 yığın + belirsizlik + dilsel özellikler | evet | 0,6915 | 0,6909 | 0,336 / 0,461 / 0,389 | −0,0028 | 1,00 |
| M8 grup yumuşak hedefli meta (G75) | evet | 0,6904 | 0,6879 | 0,373 / 0,373 / 0,373 | −0,0059 | 1,00 |
| M7 güvenilirlik ağırlıklı meta (G75) | evet | 0,6822 | 0,6928 | 0,338 / 0,492 / 0,401 | −0,0010 | 1,00 |

**Yöntem notları:**

- **G75 gürültü farkındalığı.** Ağırlıklar ve yumuşak hedefler yalnız eğitim parçasının iç çapraz uydurmasından
  hesaplandı; bir regresyon testi bunu denetliyor. Sınıf toplam ağırlığı korundu, yani Nötr bastırılmadı. Kayıt
  silinmedi, etiket değiştirilmedi.
- **G74 ablasyonu (dev).** M1'in M0'dan düşük çıkmasının nedeni özellikler değil, standartlaştırmaydı:

| Varyant | Dev Macro-F1 |
|---|---|
| BASE ölçeksiz (M0) | 0,7113 |
| BASE ölçekli | 0,7066 |
| META ölçeksiz | 0,7141 |
| META ölçekli (M1) | 0,7034 |

  M9 bu dev bulgusundan türetildi ve aynı Holm ailesine eklendi.

**Yeniden üretilebilirlik:** M9'u tek başına çalıştırmak aynı değerleri verdi: dev 0,7141, val 0,7004 ve aynı GA.
Tek karşılaştırmada düzeltmesiz p = 0,0855; yani M9 düzeltme olmadan da anlamlı değil.

**Kademeli hedefler (validation Macro-F1):**

| Hedef | Durum |
|---|---|
| 0,71 | Ulaşılamadı (en iyi 0,7004). Dev'de 0,7141 görüldü, ancak dev iyimser |
| 0,73 | Ulaşılamadı |
| 0,75 | Ulaşılamadı |
| 0,80 | Ulaşılamadı |
| 0,85 | Ulaşılamadı |

## 5. G74 — Nötr sınıfı neden düşük? (`g74_notr_analizi.json`)

**Precision tarafı:**

- Validation'da Olumlu/Nötr oranı 18,5.
- M9'da Olumlu kayıtların %3,2'si Nötr'e kayıyor. Bu, 461 yanlış pozitif demek; Nötr'ün doğru pozitif sayısı ise 354.
- Recall 0,80'e çıksa ve kayma oranı aynı kalsa, Precision ≈ 0,49 olurdu. Bu da Nötr F1 ≈ 0,61 eder.
- Sonuç: Kayma oranı değişmezse Nötr F1 ≥ 0,80 hedefine ulaşılamaz. Bu koşullu bir hesaptır; kanıtlanmış bir üst
  sınır değildir (G82 düzeltmesi).

**Recall tarafı:**

- Kaçırılan Nötr kayıtların ≈ %70'i Olumlu, ≈ %30'u Olumsuz tahmin ediliyor.
- Bunların %31,7'sini hiçbir model bulamıyor (§3).

**Eşik eğrileri** (yalnız dev; `grafikler/g74_notr_pr_egrisi.png`):

- Nötr ofseti kaydırıldığında Macro-F1 en yükseğe dev'de seçilen noktada ulaşıyor.
- Recall'u artırmak Macro-F1'i düşürüyor; başka bir sınıf kontrolsüz biçimde feda edilmeden Nötr iyileşmiyor.

## 6. G76 — İnsan doğrulamasının son hazırlığı

**Kuyruklar:**

| Kuyruk | İçerik | Amaç | Oran tahmininde kullanılır mı? |
|---|---|---|---|
| **A60_oncelikli** (yeni) | 60 kayıt; yıldız başına 12, A'nın rastgele sırasından | Hızlı ilk değerlendirme, ≈ 35 dk | Evet: fit'in doğal yıldız dağılımına ağırlıklandırılarak |
| A_temsili | 150 kayıt; yıldız-tabakalı 5 × 30 | Uyum ve oran tahmini | Evet (aynı ağırlıklandırmayla) |
| B_hedefli | 300 kayıt; Confident Learning işaretli | Yalnız iyileştirme fırsatı aramak | **Hayır** — seçim yanlı |

- **Popülasyon:** Tüm kuyruklar yalnız fit bölümünden. Sonuçlar fit kayıtlarına genellenir; validation/test için
  dolaylı kanıttır.
- **Tekrar ölçümü:** A60, A'nın alt kümesidir. A daha sonra tamamlanırsa aynı 60 kayıt ikinci kez etiketlenmiş olur;
  bu, etiketleyici-içi tutarlılığı otomatik olarak ölçer.
- **Kesinlik:** 60 kayıtta bir oranın %95 GA yarı genişliği en fazla ±0,127, 150 kayıtta ±0,080
  (`insan.effort_table`).

**Analiz:** `scripts/g76_insan_analizi.py analiz` şu oranları Wilson GA ile hesaplar:

- yıldız-metin uyuşmazlığı;
- insan etiketine göre model hatası;
- karışık duygu;
- belirsizlik, yetersiz bilgi ve ironi;
- iki etiketleyici varsa Cohen kappa.

**Mevcut durum:** Etiket yok → `durum: bekleniyor`. Hiçbir oran ya da düzeltilmiş başarım iddia edilmiyor.

**Etiket düzeltme protokolü (yalnız taslak; özgün etiketler değişmez):**

1. A60/A kuyruklarında en az iki bağımsız etiketleyici.
2. Uyum kontrolü: κ ≥ 0,6.
3. Yalnız iki etiketleyicinin de yıldızla çeliştiği kayıtlar "insan-doğrulanmış aday" sayılır.
4. Düzeltme ayrı bir sütunda tutulur.
5. Validation/test'te düzeltme **yapılmaz**.
6. Gerekirse ayrı bir görev tanımı (dilsel duygu) için yeni bir validation seti oluşturulur.

Bu protokol sahip onayı gerektirir.

## 7. G77 — Yerel eğitim ve GPU kararı

**Donanım:** CUDA GPU yok (Intel Iris Xe); i9-13900H, 15,7 GB RAM.

**Kullanılan yerel hesaplama:** ≈ 12 dakika CPU (bütçe 120 dk). Ayrıntı:

- G73: 2 × 83 sn + 9 sn yeniden üretim.
- G72, G74, G78 ve G79: her biri 1–2 dk.

Erken durma gerekçesi: üst-düzey birleştiricilerin hepsi aynı ≈ 0,70 tavanına takıldı. Daha fazla arama, validation'ı
hiperparametre arama alanına çevirirdi.

**Qwen3-1.7B kararı: eğitilmedi; yeni defter (08) hazırlanmadı; yeni GPU eğitimi istenmedi.** Gerekçeler:

- **Gradyan hatası.** Önceki gradyan denetimi hatası G59'da düzeltildi; bu bir engel değildi.
- **Kanıt yok.** Aynı ailenin 0,6B modeli (K1b) 0,6481'de kaldı. K1b'nin, T02'nin kaçırdığı Nötr kayıtlarda doğru
  olduğu pay yalnız %10,9.
- **Ortak hata.** Hiçbir model mimarisi, Nötr kayıtların %31,7'lik ortak hata bölgesini aşmadı (§3). Model
  büyütmenin kazanç sağladığına dair ölçülmüş bir işaret yok: K3 (560M) 0,6815'te kaldı.

## 8. G78 — Nihai model karşılaştırması

**Tablolar:** `reports/final_evidence/nihai_model_karsilastirmasi.csv` ve `nihai_sinif_metrikleri.csv`. Validation ve
test ayrı satırlarda verilir.

**Validation sonuçları:**

| Model | Accuracy | Macro-F1 [%95 GA] | Weighted F1 | Macro P | Macro R | Balanced Acc | Macro PR-AUC | ECE | Göreli maliyet |
|---|---|---|---|---|---|---|---|---|---|
| M9 | 0,9233 | 0,7004 [0,6855; 0,7140] | 0,9269 | 0,6904 | 0,7144 | 0,7144 | 0,7024 | 0,0039 | ≈ 16,6 (tahmin) |
| M0 | 0,9229 | 0,6999 [0,6853; 0,7133] | 0,9266 | 0,6900 | 0,7139 | 0,7139 | 0,7022 | 0,0033 | ≈ 16,6 |
| T02 | 0,9201 | 0,6938 [0,6787; 0,7072] | 0,9248 | 0,6951 | 0,7037 | 0,7037 | 0,6877 | 0,0258 | 1 (21 ms ölçüldü) |
| G21-R43 | 0,9226 | 0,6956 | 0,9259 | 0,6927 | 0,7039 | 0,7039 | 0,6907 | 0,0260 | 1 |
| K3 (XLM-R large) | 0,9079 | 0,6815 | 0,9168 | 0,6660 | 0,7140 | 0,7140 | 0,6890 | 0,0182 | ≈ 5,1 |

**Sınıf bazında, M9 (validation):**

| Sınıf | Precision | Recall | F1 [%95 GA] |
|---|---|---|---|
| Olumsuz | 0,7365 | 0,7249 | 0,7307 [0,707; 0,753] |
| Nötr | 0,3605 | 0,4574 | 0,4032 [0,367; 0,437] |
| Olumlu | 0,9741 | 0,9609 | 0,9674 |

**T02 bağımsız test (G10, ayrı):** Macro-F1 0,6773, Accuracy 0,9183, Macro Recall 0,6941. Nötr P/R/F1
0,328 / 0,404 / 0,362.

**Terfi kararı:**

- Kural değiştirilmeden uygulandı.
- M9, M0 ve M5 yalnız bootstrap+Holm denetiminde kaldı; sınıf düşüşü, Nötr Precision ve dev tutarlılığı denetimlerini
  geçtiler.
- Sonuç: **T02 korunur** (`nihai_model_secim_karari.md`).
- Yeni bir adayın testte değerlendirilmesi sahibin onayına bağlıdır. Kural geçilmediği için **önerilmez**.

**Maliyet:** Birleştiricilerin çıkarım maliyeti parametre oranından tahmin edildi; yalnız T02'nin süresi ölçüldü.

## 9. G79 — Kanıt paketi

Dosyalar (`reports/final_evidence/`):

- `tum_deneyler_envanteri.csv`
- `g79_envanter_ozeti.json`
- `nihai_model_karsilastirmasi.csv`
- `nihai_sinif_metrikleri.csv`
- `deney_kronolojisi.md`
- `basarisiz_yontemler_ve_nedenleri.md`
- `bilimsel_bulgular_ve_sinirlamalar.md`
- `nihai_model_secim_karari.md`
- `akademik_kanit_haritasi.md`

**Grafikler (`reports/figures/final_g78/`, 13 konu):**

- `macro_f1_gelisimi` (test ayrı panelde)
- `accuracy_gelisimi`
- `sinif_precision_recall_f1`
- `karisiklik_matrisleri`
- `egitim_suresi_basarim`
- `maliyet_basarim`
- `veri_dengesizligi`
- `etiket_kalitesi`
- `yontem_kazanclari`
- `ablasyon`
- `guven_araliklari`
- `nihai_secim_gerekcesi`
- G72 hata korelasyonu: `reports/data_centric_research/grafikler/g72_hata_korelasyonu.png`

**Deney sayımı:** **213 gerçek deney.**

- Sayım kuralı: ayrı ayrı uydurulmuş/eğitilmiş ve değerlendirilmiş yapılandırmalar.
- Sayılmayanlar: mevcut modellerin yeniden değerlendirmesi, yinelenen koşular, test ölçümleri, türetilmiş ortalamalar,
  smoke testleri, kodlanmış ama çalıştırılmamış ve araştırılmış ama uygulanmamış yöntemler.

**Duruma göre ayrım** (envanterde ayrı sütunlar):

| Durum | Sayı |
|---|---|
| Pilot eğitim (G37) | 54 |
| Gerçek tam eğitim / uydurma (klasik, transformer, G37 tam + tohum, G56 başlık, CPU tarama, meta) | 157 |
| Eğitimsiz türetilmiş aday, sayılan (G21-ENS, G21-PH) | 2 |
| Yalnız smoke test | 3 |
| Kodlandı, eğitilmedi | 05 defteri, 49 aday |
| Başarısız oldu | G57-K1 |
| Artefaktı kayboldu (özet kısmen kurtarıldı) | G37 ZIP |
| Araştırıldı, uygulanmadı | 5 kalem |

**Rubrik:** Resmî rubrik belgesi bulunamadı (yeniden arandı). Eşleme, G39'daki 8 başlıklı matrisin güncellemesidir.

## 10. G80 — Teknik kapanış

**Uygulama:**

- Model Laboratuvarı'na "Araştırma (G37–G80)" sekmesi eklendi. Bu sekmede:
  - T02'nin bağımsız test değeri ayrı kutuda gösteriliyor;
  - adaylar "validation" etiketiyle, Türkçe ondalık virgülüyle listeleniyor;
  - terfi grafiği, hata örtüşmesi ve Nötr eşik grafikleri yer alıyor.
- Gerçek tarayıcı kabulü (headless Edge, geçici 8505 sunucusu): 6 sayfa, 26 senaryo, 30 görünüm denetimi
  (1440/1280/1024/768/390 px). İstisna kutusu 0; yatay taşan sayfa yok.
- Kanıtlar: `reports/final_evidence/uygulama/g80_tarayici_kabul.json`, `reports/figures/uygulama_g80/` (50 ekran
  görüntüsü). Kapsam: yorum analizi, toplu analiz (17 kenar durumu CSV'si dahil), ürün analitiği ve yıldız tahmini.

**Veri hattı:**

- ETL yeniden üretimi geçti: şema ve sayımlar aynı; üretim DB'si değişmedi (SHA aynı); bölme manifesti aynı.
- SQL: 5 sorgunun 5'i bağımsız pandas denetimiyle eşleşti. Dosyalardaki farklar yalnız sorgu süreleri.

**Defterler:**

- 01, 02 ve 04 başarıyla çalıştı.
- 03, 05, 06 ve 07 Colab GPU defterleri olduğu için yerelde çalıştırılmadı (gerekçeler kayıtta).
- **Bulunan ve düzeltilen hata:** `run_notebooks.py`, 06 ve 07'yi atlama listesine almıyordu; bu yüzden "hata"
  kaydı üretiyordu. Gerekçeleriyle atlama listesine eklendi.
- 07'nin yerel SMOKE_TEST denetimi yeniden geçti (26 hücre).

**Testler:**

- Tam paket sonucu: 415 geçti (§11).
- Yeni regresyon testleri (`tests/test_g71_g80.py`, 14 test) şunları denetler:
  - çift birleştirmenin olasılıkları geri üretmesi ve simplekste kalması;
  - güvenilirlik ağırlıklarının sınıf toplamını koruması;
  - yumuşak hedef ağırlıkları;
  - kısıtlı füzyon ağırlıklarının simplekste kalması;
  - çapraz uydurmada ağırlık işlevinin yalnız eğitim indekslerini görmesi (sızıntı denetimi);
  - kapılı uzmanın geri dönüşü;
  - insan analizinin etiket yokken boş kalması, alt çizgili ad ayrıştırması ve B kuyruğunun yaygınlık dışı tutulması;
  - Wilson aralığı;
  - Laboratuvar sayfası ve özetin test değerini ayrı tutması.
- Bağımlılıklar: `pip check` temiz. Yeni bağımlılık yok (`torch` ve `scikit-learn` zaten kilitli); `requirements.txt`
  değişmedi.

**Gizlilik ve güvenlik:**

- Git'e alınmayanlar: ham yorumlar, kuyruklar (`reports/manual_review/`), satır düzeyi tahmin dizileri
  (`artifacts/evaluation/datacentric/`) ve model ağırlıkları.
- `tests/test_repository_safety.py` geçti.

**Lisans:** Veri setinin MIT etiketi G40'tan sonra yeniden doğrulanamadı; README'de açıkça yazıyor. Kod lisansı
seçilmedi (sahip kararı).

**Commit:** Yerel commit yapıldı; push yapılmadı.

## 11. Test sonucu

- `pytest` tam paket: **415 geçti**, 0 başarısız, 3 uyarı (33,8 sn). Önceki 401 teste 14 yeni test eklendi.
- `pip check`: "No broken requirements found".
- Ham çıktı: `artifacts/evaluation/pytest_g80.txt` (git dışı).

## 12. Sahibe kalan zorunlu işler

1. **İnsan doğrulaması.** `start_veri_odakli_etiketleme.bat` ile A60_oncelikli kuyruğunu etiketle (≈ 35 dk). Mümkünse
   ikinci bir kişiye de etiketlet. Ardından `python scripts/g76_insan_analizi.py analiz` çalıştır. Bu iş rubriğin
   R15 maddesini de kapatır.
2. **Karar.** Görev tanımının değiştirilmesi ya da etiket düzeltmesi (§6 protokolü) yalnızca insan sonuçlarından
   sonra anlamlıdır.
3. **Lisans.** Veri setinin lisansını Kaggle sayfasında yeniden doğrula ve kod lisansını seç.
4. **Rubrik.** Resmî rubrik belgesini proje klasörüne ekle ve `akademik_kanit_haritasi.md`'yi buna göre gözden
   geçir.
5. **Akademik metin.** Final raporunu ve sunumu sen yaz (Word/PDF/PPT bu aşamada bilinçli olarak üretilmedi).
   Yapay zekâ kullanım beyanını ekle.
6. **Onay gerektiren işlemler (yapılmadı):**
   - yeni adayın test değerlendirmesi (önerilmez);
   - üretim modelinin değiştirilmesi;
   - GitHub'a yükleme.
