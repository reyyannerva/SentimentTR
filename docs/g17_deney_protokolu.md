# G17 — Deney Protokolü (önceden kayıt)

Bu belge, G17–G22 kapsamındaki yeni deneylerden **önce** yazılmıştır (2026-12-12). Bu deneylerin sonuçları
protokolü değiştirmek için kullanılmaz.

## 1. Korunan temel

| Öğe | Konum / değer |
|---|---|
| Geri dönüş noktası | Git etiketi `v1.0-g15` (commit `c896c53`); geliştirme dalı `g17-iyilestirme` |
| Dondurulmuş nihai model | `artifacts/models/g092/T02/` (salt okunur; SHA-256 değerleri `reports/metrics/final_model_registry.json`) |
| Bölme parmak izi | `4aa0b26a…7aaa` (değişmez) |
| Orijinal test sonuçları | `reports/metrics/final_test_evaluation.json` (değişmez; "orijinal dondurulmuş değerlendirme") |
| Orijinal kalibratör | `artifacts/models/g092/T02/reliability_calibrator.joblib` (silinmez) |

Yeni çıktılar ayrı dizinlere yazılır:

- Modeller: `artifacts/models/g21/<koşu>/`
- Metrikler: `reports/metrics/g1x_*.json`

Mevcut dosyaların üzerine yazılmaz. `finetune.py`, tamamlanmış bir koşu dizinine tekrar yazmayı reddeder.

## 2. Veri kullanımı

| Küme | Kayıt | Kullanım |
|---|---:|---|
| fit (train, dev dışı) | 66.968 | Ağırlık güncellemesi |
| dev (train içi, grup-ayrık) | 7.441 | Kontrol noktası seçimi, kalibrasyon fiti, eşik/ofset seçimi |
| validation | 15.949 | Adayların karşılaştırılması (geliştirme kümesi). G09 boyunca 75'ten fazla kez kullanıldı; iyimser olabilir |
| test | 15.946 | **Yeni adaylar için kullanılmaz.** Tek istisna, G00'da önceden planlanmış K2 karşılaştırmasıdır (aşağıda) |

- Test kümesinin sonuçları G10'da görüldü. Bu nedenle hiçbir yeni sonuç "bağımsız test" olarak sunulmaz.
- Elimizde dokunulmamış, uyumlu ve dış bir değerlendirme kümesi yoktur.
- Lisansı ve etiket tanımı doğrulanmamış bir dış veri seti indirilmez. Bu durum bir sınırlılık olarak raporlanır.

## 3. K2 istisnası (kullanıcı onaylı, tek seferlik)

- G08'de dondurulmuş E01–E06 modelleri test kümesinde **bir kez** değerlendirilir.
- Önce artefakt özetleri ve G08 manifest tarihi doğrulanır.
- Sonuç model seçimini, ayarı veya başka hiçbir kararı etkilemez.
- Kayıtta "test sonuçları görüldükten sonra yapılan, önceden planlanmış dondurulmuş model karşılaştırması" olarak işaretlenir.

## 4. Adaylar (G20–G22)

| Kimlik | Tanım | Gerekçe (G16 kanıtı) |
|---|---|---|
| G21-R43, G21-R44 | T02 tarifinin aynısı; tohum 43 ve 44 | Tek tohum vardı; Nötr F1 kontrol noktaları arasında 0,33–0,39 salınıyordu |
| G21-MT | Ortak kodlayıcı + 3 sınıf (T02 kaybı) + 5 yıldız yardımcı başlık, λ = 0,5 | T03 hiç çalıştırılmamıştı; gerçek 5 yıldız tahmini için de gerekli |
| G21-LS | T02 + label smoothing 0,1 | Nötr'de %8,4 çelişkili etiket (gürültü) |
| G21-LA | Logit ayarlı kayıp (ağırlıksız, τ = 1) | Dengesizliğe ilkeli alternatif |
| G21-PH | Eğitimsiz, sonradan logit ofseti; dev'de seçilir, validation'da raporlanır | Karar sınırı önyargısı |
| G21-ENS | Tohum topluluğu (olasılık ortalaması) | En az 2 tohum tamamlanırsa |

Bütçe ve sıralama:

- Yerel GPU yok. Bir CPU koşusu ≈ 4 saat sürüyor (ölçüldü: 1,5–2,5 sn/adım).
- Yerel sıra: R43 → MT → R44.
- LS ve LA yalnızca Colab iş akışında hazırlanır; yerelde zaman kalırsa çalıştırılır.
- Hiperparametre ızgarası yoktur.

Donanım farkı: Orijinal T02 Colab T4 üzerinde fp16 ile, yeni koşular CPU üzerinde fp32 ile eğitilir. Tohum varyansı bu
farkı da içerir ve böyle raporlanır.

## 5. Karşılaştırma ve terfi kuralı (önceden tanımlı)

Bir aday T02'nin yerine ancak aşağıdaki koşulların **hepsi** sağlanırsa geçer:

1. Validation Macro-F1 ≥ T02 tohum ortalaması + 0,01. Tek tohumlu bir aday için T02'nin gözlenen tohum aralığının üst
   ucu + 0,01.
2. Hiçbir sınıfın F1 değerinde 0,01'den büyük düşüş yok.
3. Dengeli doğrulukta düşüş yok.
4. T02'ye karşı eşleştirilmiş grup bootstrap %95 güven aralığı (Macro-F1 farkı, `text_group_id` birimi, 2.000 tekrar)
   sıfırı içermiyor.
5. CPU tek metin çıkarımı ≤ 60 ms ve RAM ≤ 1,5 GB.

Bu koşullardan biri bile sağlanmazsa T02 korunur. Başarısız deneyler de raporlanır.

Pareto ölçütleri ayrıca raporlanır: Macro-F1, en düşük sınıf F1'i, dengeli doğruluk, doğruluk, sınıf bazında P/R,
ECE/Brier/NLL ve tohum standart sapması.

## 6. 5 yıldız tahmini (G22)

- Yıldız yalnızca hedeftir; hiçbir zaman girdi değildir.
- Raporlanacak metrikler: 5 sınıf doğruluk, Macro-F1, yıldız bazında P/R/F1, MAE (en olası ve beklenen),
  karesel ağırlıklı kappa (QWK), komşu yıldız doğruluğu.
- Taban modeller: her zaman 5★, eğitim dağılımı, TF-IDF + LR (5 sınıf).
- Uygulamada yalnızca şu koşullar sağlanırsa "deneysel" etiketle gösterilir: validation QWK ≥ 0,60, 1★ ve 5★ F1 ≥ 0,50
  ve 3 sınıf başlıkla tutarsızlık açıkça gösteriliyor. Aksi hâlde yalnızca Model Laboratuvarı'nda yer alır.

## 7. Kalibrasyon ve belirsizlik (G23)

- Kalibrasyon yöntemleri yalnızca dev ayrımında fit edilir; seçim validation üzerinde yapılır.
- Karşılaştırılan yöntemler: mevcut izotonik (en yüksek olasılık → doğruluk), sıcaklık ölçekleme, vektör ölçekleme.
- Seçim kuralı: validation NLL en düşük olan, ancak ECE değeri izotonik yöntemin ECE değerinden en fazla 0,005 daha
  kötü olabilir.
- Güven eşikleri dev üzerinde hedef doğruluğa göre seçilir: Yüksek ≥ %95, Orta ≥ %80. Validation'da kapsama ve
  doğrulukla raporlanır.
- Yeni kalibratör test kümesinde **değerlendirilmez**. Orijinal test ECE değerleri eski kalibratöre aittir ve öyle
  etiketlenir.
