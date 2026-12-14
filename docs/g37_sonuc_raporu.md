# G37 — İleri NLP araştırma defteri: sonuç raporu

**Açık beyan:** Bu çalışmada **hiçbir gerçek GPU eğitimi yapılmadı** ve **yeni bir başarım sayısı üretilmedi**. Bütün
model başarım sayıları önceki, belgelenmiş artefaktlardan (G092-T02, G21) alınmıştır. Yerelde yalnızca küçük, rastgele
başlatılmış bir modelle CPU'da kod yolu denetimi yapıldı. Hiçbir makalenin tam metni okunamadı.

## 1. Görev durumu

| # | Teslim | Durum | Yer |
|---|---|---|---|
| 1 | Colab GPU araştırma defteri (40 bölüm) | **UYGULANDI — GPU'DA ÇALIŞTIRILMADI** · yerelde küçük modelle uçtan uca DOĞRULANDI | `notebooks/06_sentimenttr_advanced_research_colab.ipynb` |
| 2 | Literatür araştırması | TAMAMLANDI (arama özeti / kayıt düzeyinde; tam metin **doğrulanmadı**) | `docs/g37_literatur_arastirmasi.md`, `reports/metrics/g37_literatur.csv` |
| 3 | Hipotez tablosu (H1–H11) | TAMAMLANDI | `docs/g37_deney_envanteri.md` §2, defter Bölüm 4 |
| 4 | Önceki deney envanteri | TAMAMLANDI (artefaktlardan doğrulandı) | `docs/g37_deney_envanteri.md` §1 |
| 5 | Yeni deney öncelik tablosu (54 deney) | TAMAMLANDI | `docs/g37_deney_envanteri.md` §3 |
| 6 | Yardımcı modüller (`sentimenttr.lab`, 12 modül) | UYGULANDI + DOĞRULANDI (CPU) | `src/sentimenttr/lab/` |
| 7 | Otomatik testler | DOĞRULANDI: 70 yeni test geçti; depo 350 geçti / 1 başarısız (gerçek bulgu, §5) | `tests/test_lab.py` |
| 8 | Gizlilik denetimli Colab paketi | DOĞRULANDI | `data/export/sentimenttr_g37_colab_paketi.zip` |
| 9 | SHA-256 manifesti | DOĞRULANDI | `data/export/sentimenttr_g37_colab_paketi.manifest.json` |
| 10 | Türkçe Colab kılavuzu | TAMAMLANDI | `docs/g37_colab_kilavuzu.md` |
| 11 | GPU bütçesi ve profil karşılaştırması | TAMAMLANDI — süreler **ölçülmemiş varsayım**; defter GPU'da ölçüp günceller | kılavuz §3, defter Bölüm 11 |
| 12 | Kontrol noktası ve devam kılavuzu | UYGULANDI + DOĞRULANDI (bit düzeyinde aynı devam, CPU) | kılavuz §4, defter Bölüm 40 |
| 13 | Sonuç dışa aktarma ve yerel içe aktarma | UYGULANDI + DOĞRULANDI (CPU) | `sentimenttr.lab.importer`, kılavuz §7 |
| 14 | Bilimsel model seçim protokolü | TAMAMLANDI | `docs/g37_model_secim_protokolu.md` |
| 15 | Yerel doğrulama raporu | TAMAMLANDI | `docs/g37_dogrulama_raporu.md` |
| — | Gerçek GPU eğitimi, gerçek başarım, terfi kararı | **ENGELLİ** (yerelde GPU yok; uzun CPU eğitimi yasak) | kullanıcının Colab'da çalıştırması gerekir |
| — | Co-teaching, OHEM, OOF yığınlama, LoRA, SWA, büyük kodlayıcılar, dış duygu modelleri, veri manipülasyonu, sınırsız Optuna | **REDDEDİLDİ** (gerekçeler envanter §4) | |

## 2. 05 defterinden farklar
05 (G34) hiç çalıştırılmamış bir aday listesiydi. 06: (a) 40 bölümlü görünür bilimsel akış — veri analizi, formüller,
gradyan denetimi, öğrenme eğrileri, aşırı öğrenme, hata, kalibrasyon, karar kuralı, topluluk, ablasyon, istatistik, beş
yıldız, gömme, Pareto; (b) aşamalı planlayıcı (pilot → tam → birleşim → tohum) ve GPU ölçümüyle bütçe; (c) bit düzeyinde
devam, imza koruması, OOM'da mikro-parti küçültme, disk denetimi, canlı ilerleme; (d) yeni aileler: metin görünümü (P),
açık hedefli/sınıf-farkında örnekleme, LDAM-DRW, SCE, GCE, TabiBERT/Cosmos, LLRD/EMA/MSD/R-Drop/LP-FT/uzun eğitim, OvR ve
Nötr-önce hiyerarşi, CORN/LDL/tutarlılık/belirsizlik ağırlığı/yalnız-yıldız, grup-farkında SupCon, grup yumuşak hedef,
OOF, veri haritası, müfredat; (e) 05 paketindeki fp16 özyineleme hatası G37 paketinde düzeltilmiş olarak gelir.

## 3. Literatür — ne doğrulandı?
Tam metni okunan makale **yok**. Arama özeti + arXiv/yayıncı kaydı düzeyinde: Cao vd. 2019 (LDAM-DRW, resmi kod
parametreleri), Wang vd. 2019 (SCE), Khosla vd. 2020, Gunel vd. 2021, Shi–Cao–Raschka 2023 (CORN), Gao vd. 2017,
Kendall vd. 2018, Liang vd. 2021, Inoue 2019, Mosbach vd. 2021, Swayamdipta vd. 2020, TabiBERT (arXiv:2512.23065; sözlük
boyutu ve skorlarda çelişki), Cosmos BERT, Öcal 2025, TrGLUE, yıldız–metin uyumsuzluğu ön baskıları. Önceki proje
incelemesinden (G31): Zhang & Sabuncu, Northcutt vd., Ren vd., Menon vd., Teke vd. Bu veri setini kullanan hakemli yayın
doğrulanamadı.

## 4. Yeni olan ve önceden denenen
Önceden denenen (tekrar edilmez): ağırlıklı/ağırlıksız CE (T01/T02), tohum 43/44, CE5 çok görev, tohum topluluğu, sonradan
ofset/logit ayarı, sıcaklık/vektör/izotonik kalibrasyon. G37'de yeni olan 53 aday için bkz. envanter §3.

**Nötr için en umut verici (yerel veri kanıtına dayalı hipotezler):** P01 (cased girdi; T02 cased modele küçük harf
veriyordu, kayıtların ≈%57'sinde harf bilgisi var), B05/B02 ılımlı dengeleme, C02/C03 önsel düzeltmeli kayıplar, I01 grup
yumuşak hedef (Nötr çelişki oranı 0,080; diğerleri 0,018/0,042), G01/G02 sıralı yardımcı görev, D03 TabiBERT.

## 5. Veri kalitesi araştırması (yerel, gerçek veriyle; `reports/metrics/g37_veri_arastirmasi.json`)
fit: 3.718 / 3.249 / 60.001 (dengesizlik 18,5). 60.106 metin grubu; 626 yıldız-çelişkili (5.390 kayıt), 204
duygu-çelişkili (2.850 kayıt; en çok Nötr–Olumlu, 150 grup). İndirgenemez hata tabanı: fit 295 kayıt (%0,44), validation
101 (%0,63); kâhin üst sınırı validation Nötr duyarlılığı **0,911**. Token: medyan 12, p99 69; max_len 72'de kesilme %0,66
(cased %0,74), 128'de ≈0. Nötr kaldıracı: kararsızlık 5,1×, zıtlık bağlacı 2,6×, olumsuz ipucu 2,1×, olumsuzlama 2,0×;
emoji 0,3×. Güvenli öğrenme işaret oranı (G19 OOF): Olumsuz 0,21 · Nötr 0,24 · Olumlu 0,10 — kayıt silinmez. 731 ürün
(anonim anahtar), medyan 58 yorum/ürün.

**Bulunan hata:** `research/losses.py::_up` sonsuz özyineleme → 05 defteri GPU'da (fp16) kayıp hesaplarken çökerdi. G37'de
düzeltildi. **Eski G35 paketi hâlâ hatalı sürümü içeriyor** (`test_package_sources_match_repository` bunu yakalıyor). 05
defteri kullanılacaksa önce paketi ve defteri yeniden üretmek gerekir
(`python -m sentimenttr.research.colab_package` + `python scripts/build_colab_notebook.py`); bu 05 defterindeki
SHA'yı değiştireceği için kullanıcı kararına bırakıldı.

## 6. Gerçekte çalıştırılan testler
`pytest` 350 geçti / 1 başarısız (yukarıdaki gerçek bulgu); `tests/test_lab.py` 70/70; paket denetimi GEÇTİ; duman testi
GEÇTİ (49 deney, bit düzeyinde devam, yeniden kullanım, uyumsuzluk reddi, CPU reddi, dışa/içe aktarma); defter 06 kopyası
yerelde 35/35 hücre hatasız. Ayrıntı: `docs/g37_dogrulama_raporu.md`.

## 7. GPU profilleri, maliyet ve başlangıç önerisi
| Profil | Tahmini süre (T4, ölçülmemiş) | Disk |
|---|---|---|
| SMOKE_TEST | 10–20 dk | 1,5 GB |
| QUICK_RESEARCH | ≈2,4–3,6 sa | 4 GB |
| STANDARD_RESEARCH | ≈4,7–7 sa | 7 GB |
| EXTENDED_RESEARCH | ≈7–10,4 sa | 12 GB |
| FULL_CONFIRMATION | ≈1,1–1,7 sa | 4 GB |

Ücretli servis kullanılmadı; ücretsiz Colab süre/GPU garanti etmez. **Başlangıç:** önce `SMOKE_TEST` (gerçek BERTurk ile
kod yollarını ve GPU hızını doğrular), sonra `QUICK_RESEARCH`. Uzun profillerde `DRIVE_KULLAN = True`.

## 8. Colab'a yüklenecek / indirilecek dosyalar
**Yükle:** `notebooks/06_sentimenttr_advanced_research_colab.ipynb`, `data/export/sentimenttr_g37_colab_paketi.zip`
(SHA-256 `b7ac7aa2cd2dd7e10201e665a5c355e540370be6e9e9eabf95932d65ecd17b6b`).
**İndir:** Bölüm 39'un ürettiği `g37_sonuclar_<PROFIL>_<tarih>.zip`. Yerelde:
`python -m sentimenttr.lab.importer --zip <dosya>.zip` → `reports/metrics/g37_colab_sonuclari.json`.

## 9. Gerçek GPU eğitimi bekleyen işler
Tüm deneylerin gerçek eğitimi ve sonuçları; GPU adım süresi ölçümü; D ailesi kodlayıcıların indirme/uyumluluk denetimi
(özellikle TabiBERT/ModernBERT ile transformers ≥4.48); pilot sıralaması, tam eğitim, birleşimler, tohum kararlılığı;
karar kuralı/topluluk değerlendirmesi; T02'ye karşı istatistiksel karşılaştırma ve terfi kararı. Hiçbir aday ölçütleri
sağlamazsa G092-T02 korunur.
