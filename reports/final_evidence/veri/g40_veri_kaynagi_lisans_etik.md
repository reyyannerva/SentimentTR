# G40 — Veri kökeni, lisans, kayıt mutabakatı, etik risk kaydı ve gizlilik notları

Ayrıntılı veri sözlüğü yeniden yazılmamıştır: **`docs/veri_sozlugu.md`** (şema, alanlar, köken tablosu) ve
**`docs/veri_kaynagi_ve_dogrulama.md`** (G02 doğrulaması) güncel ve geçerlidir. Bu dosya rapor bölümü 2 (Veri seti, etik,
lisans) için kanıtları tek yerde toplar.

## 1. Köken (provenance)

| Öğe | Değer | Kanıt |
|---|---|---|
| Kaynak | Kaggle — "Trendyol Product Reviews and Ratings Dataset", yayıncı `alpsencerzdemir`, sürüm 1 | `reports/metrics/dataset_verification.json` |
| Toplama yöntemi (yayıncı beyanı) | Trendyol ürün sayfalarından kazıma (scraper bağlantısı Kaggle sayfasında) | G02 sayfa incelemesi; bağımsız doğrulanmadı |
| Dosya | `data/raw/trendyol.csv`, UTF-8 (BOM yok), 110.180 satır, 3 sütun (`product_name`, `review_rating`, `review_body`) | SHA-256 `ff7bc621…6b18` (başlangıç hash dosyası) |
| Toplama tarihi | Yayıncı tarafından belirtilmemiş / doğrulanmadı | — |
| Ürün sayısı | 735 | SQL S4 / `analysis_product_statistics` |

## 2. Lisans

- G02'de Kaggle sayfasında **MIT** lisans etiketi görüldü (`docs/veri_kaynagi_ve_dogrulama.md`).
- G40'ta (2026-12-13) Kaggle sayfasına bu ortamdan yeniden erişilemedi; lisans etiketi **yeniden doğrulanamadı**.
- **G86'da (2026-12-14) birincil kaynaktan doğrulandı:** Kaggle genel API'si `licenseName: MIT` ve 16.559.393 bayt
  toplam boyut döndürdü. Bu boyut yerel `trendyol.csv` ile aynıdır (`kaggle_lisans_dogrulamasi.json`).
- Kazınmış içerik için platformun (Trendyol) kullanım koşulları ile yayıncının MIT etiketi arasındaki ilişki hukuken
  değerlendirilmedi. **Muhafazakâr öneri:** ham veriyi depoda yeniden dağıtmayın (zaten `.gitignore`'dadır); README'de
  Kaggle bağlantısı + yerel edinme talimatı verin. Projenin kendi kodu için lisans seçimi kullanıcıya bırakılmıştır
  (onaysız lisans seçilmedi).

## 3. Kayıt mutabakatı (hepsi bu oturumda veritabanından / artefaktlardan yeniden okundu)

| Aşama | Kayıt | Fark | Açıklama | Kanıt |
|---|---|---|---|---|
| Ham CSV | 110.180 | — | 0 eksik, 0 geçersiz puan | `dataset_verification.json` |
| Bronze | 110.180 | 0 | ham satırların birebir kopyası | SQL / `g41_etl_yeniden_uretim.json` |
| Silver | 106.304 | −3.876 | birebir yinelenen satırlar (ürün+puan+metin; ilk korunur) | `preprocessing_summary.json` |
| Ön işleme sonrası boş | 0 | 0 | — | `preprocessing_summary.json` |
| Gold (görünüm) | 106.304 | 0 | Silver'ın salt-okunur görünümü | `gold_model_ready` |
| train / validation / test | 74.409 / 15.949 / 15.946 | toplam 106.304 | StratifiedGroupKFold (text_group_id), tohum 42 | `split_summary.json`, `g44_sizinti_denetimi.json` |
| G37 iç ayrım | fit 66.968 + iç dev 7.441 = 74.409 | — | yalnızca train içinden | G37 paketi manifesti |

Sınıf dağılımı (Silver): Olumsuz 5.904 (%5,55) · Nötr 5.157 (%4,85) · Olumlu 95.243 (%89,59) — SQL S2.
Vize önerisindeki "978 çelişkili metin" G02'de yeniden üretilemedi: 925 çok-puanlı metin grubu (8.001 satır) ve 269
çok-duygulu grup (3.980 satır) bulundu; farkın nedeni (tanım farkı olabilir) doğrulanmadı.

## 4. Etik risk kaydı

| # | Risk | Olasılık / etki | Alınan önlem | Kalan risk |
|---|---|---|---|---|
| E1 | Yorumlarda kişisel veri (e-posta, telefon, URL) | Düşük / orta | Ön işlemede maskeleme; desen eşleşmesi tüm veride **0** (`preprocessing_summary.json → privacy_masking`) | Ad/soyad, adres gibi desensiz veriler maskelenmez; tam anonimlik iddia edilmez |
| E2 | Ham verinin yeniden dağıtımı | Orta / orta | `data/` Git dışı; yayın manifesti (G55) ham veri içermez | Kanıt klasöründe maskeli kısa alıntılar var (G46) — yayın öncesi gözden geçirilmeli |
| E3 | Yıldız puanının duygu etiketi olarak kullanımı (zayıf etiket) | Yüksek / yüksek | Sınırlılık açıkça belirtilir; çelişkili gruplar işaretlenir; insan inceleme formu hazır (0/60 etiketli). G81: A60 60/60 etiketlendi (tek değerlendirici, YZ danışmanlı; yorum metinleri danışma için üçüncü taraf YZ hizmetine iletilmiş olabilir) | Etiket gürültüsü yalnızca 60 kayıtlık örneklemde ölçüldü |
| E4 | Sınıf dengesizliği → azınlık sınıflarında düşük başarım | Kesin / yüksek | Macro-F1 birincil ölçüt; sınıf ağırlıkları; Nötr F1 (0,36) açıkça raporlanır | Nötr tahminleri güvenilir değil |
| E5 | Ürün/satıcı hakkında otomatik yargı | Orta / orta | Uygulamada "yıldızdan türetilmiş" ve "betimleyici" uyarıları; ürün analitiği karar aracı olarak sunulmaz | Kullanıcı yanlış yorumlayabilir |
| E6 | Dağılım kayması (başka platform/dönem) | Orta / orta | Sınırlılık; ürün düzeyinde ayrı test yok (703/735 ürün train ve testte ortak) | Yeni ürünlere genelleme ölçülmedi |
| E7 | Yüklenen kullanıcı CSV'lerinin saklanması | Düşük / orta | Dosyalar yalnızca bellekte işlenir; diske yazılmaz; çevrimdışı çalışma | Günlük dosyalarında metin tutulmaz (G51'de doğrulanmalı) |

## 5. Güvenli örnek politikası

- Rapor ve sunumda **sentetik** örnekler tercih edilmelidir (`examples/demo_yorumlari.csv`, G49 tanılama örnekleri).
- Gerçek veri örnekleri yalnızca maskeli, kısaltılmış ve ürün adı olmadan kullanılmalıdır
  (`reports/final_evidence/hata_analizi/g46_gercek_hata_ornekleri.md`).
- Ürün adları ürün analitiği ekran görüntülerinde görünür (S4 sorgusu, ürün sayfası). Bunlar kamuya açık ürün başlıklarıdır;
  kişi verisi değildir, ancak raporda olumsuz bir ürünü adıyla vurgulamaktan kaçınılması önerilir.
