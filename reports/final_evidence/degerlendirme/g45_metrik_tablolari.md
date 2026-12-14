# G45 — Doğrulanmış metrik tabloları ve deney envanteri

Bu dosya `python scripts/build_metric_tables_g45.py` ile kayıtlı artefaktlardan üretilir; elle sayı girilmemiştir. Validation sonuçları model seçimi için, bağımsız test sonuçları yalnızca nihai ölçüm için kullanılmıştır.

## 1. Deney envanteri (kayıtlı aday sayıları)

| Aşama | Kaynak | Aday sayısı | Değerlendirme |
|---|---|---|---|
| G08 taban çizgileri | reports/metrics/baseline_comparison.csv | 7 | validation |
| G09 klasik optimizasyon | reports/metrics/optimization_comparison.csv | 55 | validation |
| G09.1 gelişmiş (sıralı/hiyerarşik/e5/füzyon) | reports/metrics/advanced_comparison.csv | 21 | validation |
| G09.2 BERTurk + füzyon (seçilmiş özet) | reports/metrics/transformer_comparison.csv | 12 | validation |
| G21 tarif tohumları + adaylar | reports/metrics/g21_model_gelistirme.json | 3 tohum + 3 aday | validation |
| K2 öneri araştırma sorusu (kelime vs karakter) | reports/metrics/k2_word_char_test.csv | 6 | bağımsız test |
| G10 nihai test | reports/metrics/final_test_comparison.csv | 3 | bağımsız test |

## 2. Bağımsız test — nihai modeller (G10)

Kaynak: reports/metrics/final_test_comparison.csv · test n = 15.946 · Macro-F1 %95 GA grup-bootstrap.

| Model | Doğruluk | Dengeli doğ. | Macro-F1 | Macro-F1 %95 GA | Ağırlıklı F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu |
|---|---|---|---|---|---|---|---|---|
| G092-T02 | 0.9183 | 0.6941 | 0.6773 | [0.6586; 0.6953] | 0.9221 | 0.7042 | 0.3617 | 0.9659 |
| G091-010 | 0.9086 | 0.6709 | 0.6522 | [0.6329; 0.6710] | 0.9122 | 0.6534 | 0.3442 | 0.9589 |
| E00 | 0.8960 | 0.3333 | 0.3150 | [0.3136; 0.3163] | 0.8468 | 0.0000 | 0.0000 | 0.9451 |

## 3. Neden doğruluk (accuracy) yeterli değil

Çoğunluk sınıfı tabanı E00 (her yoruma 'Olumlu' der) validation'da doğruluk **0.8959** elde eder, ancak Macro-F1 yalnızca **0.3150**'tir ve Olumsuz/Nötr F1 = 0'dır. Veri %89,6 Olumlu olduğundan doğruluk azınlık sınıflarındaki başarısızlığı gizler. Bu nedenle birincil ölçüt Macro-F1; ek olarak sınıf bazında F1, dengeli doğruluk ve karışıklık matrisi raporlanır. Örnek: E01 (dengesiz LR) doğrulukta E02'den (dengeli LR) yüksektir (0.9214 vs 0.8560) ama Macro-F1'de düşüktür (0.6005 vs 0.6171).

## 4. Validation — aday karşılaştırması (model seçimi)

Kaynak: reports/metrics/transformer_comparison.csv

| Aşama | Aday | Doğruluk | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Eğitim–val. açığı |
|---|---|---|---|---|---|---|---|
| G08 | E00 | 0.8959 | 0.3150 | 0.0000 | 0.0000 | 0.9451 | – |
| G08 | E02 | 0.8560 | 0.6171 | 0.6406 | 0.2828 | 0.9279 | – |
| G09 | G09-049 | 0.9082 | 0.6532 | 0.6753 | 0.3266 | 0.9579 | 0.1819 |
| G09 | G09-050 | 0.8971 | 0.6522 | 0.6667 | 0.3375 | 0.9524 | 0.1724 |
| G09.1 | G091-002 | 0.9045 | 0.6341 | 0.6094 | 0.3350 | 0.9578 | 0.1627 |
| G09.1 | G091-003 | 0.9204 | 0.6350 | 0.6743 | 0.2673 | 0.9634 | 0.2104 |
| G09.1 | G091-010 | 0.9083 | 0.6571 | 0.6810 | 0.3324 | 0.9579 | 0.1653 |
| G09.1 | G091-012 | 0.8855 | 0.6061 | 0.5882 | 0.2848 | 0.9455 | 0.0232 |
| G09.1 | G091-019 | 0.9095 | 0.6568 | 0.6803 | 0.3317 | 0.9585 | 0.1566 |
| G09.2 | T01 | 0.9242 | 0.6513 | 0.6983 | 0.2884 | 0.9671 | 0.0432 |
| G09.2 | T02 | 0.9216 | 0.6922 | 0.7194 | 0.3905 | 0.9667 | 0.1490 |
| G09.2 | T04(T02+G091-010) | 0.9219 | 0.6925 | 0.7216 | 0.3894 | 0.9665 | – |

## 5. Tohum mutabakatı (ortalama ± std iddiaları)

Kaynak: reports/metrics/g21_model_gelistirme.json → recipe_seeds (n_seeds = 3). Tüm değerler validation.

| Koşu | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Dengeli doğ. |
|---|---|---|---|---|---|
| T02 (tohum 42, GPU fp16) | 0.6922 | 0.7194 | 0.3905 | 0.9667 | 0.7065 |
| G21-R43 (tohum 43, CPU) | 0.6918 | 0.7281 | 0.3831 | 0.9642 | 0.7189 |
| G21-R44 (tohum 44, CPU) | 0.6838 | 0.7070 | 0.3835 | 0.9609 | 0.7130 |

Yeniden hesaplanan Macro-F1: ortalama **0.6893 ± 0.0047** (örneklem std, ddof=1, n = 3). Belgelerde geçen '0,6893 ± 0,0047' ifadesi bu 3 koşuya karşılık gelir. Uyarılar: (i) yalnızca 3 tohum vardır; std tahmini kaba bir belirsizlik göstergesidir, güven aralığı değildir; (ii) tohum 42 GPU fp16, tohum 43/44 CPU'da eğitildi — donanım/kesinlik farkı tohum etkisinden ayrılamaz; (iii) G09'daki '± ' değerleri tohum değil, 3 katlı grup çapraz doğrulama kat dağılımıdır (docs/gelismis_modeller.md). İkisi karıştırılmamalıdır.

## 6. Öneri araştırma sorusu — kelime vs karakter TF-IDF (K2, bağımsız test)

Kaynak: reports/metrics/k2_word_char_test.csv. Vize önerisindeki tasarım (LR / dengeli LR / MNB × kelime / karakter).

| Deney | Açıklama | Doğruluk | Macro-F1 | Dengeli doğ. | F1 Olumsuz | F1 Nötr | F1 Olumlu |
|---|---|---|---|---|---|---|---|
| E01 | Kelime TF-IDF + LR | 0.9205 | 0.5883 | 0.5407 | 0.5947 | 0.2084 | 0.9617 |
| E02 | Kelime TF-IDF + dengeli LR | 0.8638 | 0.6195 | 0.7002 | 0.6178 | 0.3070 | 0.9336 |
| E03 | Kelime TF-IDF + MNB | 0.9012 | 0.3785 | 0.3679 | 0.1826 | 0.0051 | 0.9479 |
| E04 | Karakter TF-IDF + LR | 0.9210 | 0.5910 | 0.5475 | 0.6028 | 0.2083 | 0.9620 |
| E05 | Karakter TF-IDF + dengeli LR | 0.8508 | 0.6088 | 0.7042 | 0.6114 | 0.2897 | 0.9252 |
| E06 | Karakter TF-IDF + MNB | 0.8995 | 0.3693 | 0.3624 | 0.1478 | 0.0127 | 0.9473 |

Gözlem (yalnızca bu tek bölme ve tek tohum için): karakter TF-IDF, kelime TF-IDF'e göre Macro-F1'i iyileştirmedi (LR 0.5883→0.5910, dengeli LR 0.6195→0.6088, MNB 0.3785→0.3693). Bu sonuç bir anlamlılık testi içermez; genelleme iddiası yapılmamalıdır.

## 7. Ablasyon (validation; yeni eğitim yapılmadı — kayıtlı adaylar eşleştirildi)

| Etken | Karşılaştırma | Macro-F1 (önce → sonra) | F1 Nötr (önce → sonra) | Kaynak |
|---|---|---|---|---|
| Sınıf ağırlıklandırma (kelime, LR) | E01 → E02 | 0.6005 → 0.6171 (+0.0166) | 0.2121 → 0.2828 | baseline_comparison.csv |
| Sınıf ağırlıklandırma (karakter, LR) | E04 → E05 | 0.5904 → 0.6049 (+0.0145) | 0.1783 → 0.2819 | baseline_comparison.csv |
| Temsil: kelime → karakter (LR) | E01 → E04 | 0.6005 → 0.5904 (-0.0100) | 0.2121 → 0.1783 | baseline_comparison.csv |
| Sınıflandırıcı: MNB → LR (kelime) | E03 → E01 | 0.3851 → 0.6005 (+0.2153) | 0.0052 → 0.2121 | baseline_comparison.csv |
| Kelime+karakter birleşimi (LR) | E01 → G09-007 | 0.6005 → 0.6201 (+0.0196) | 0.2121 → 0.2332 | optimization_comparison.csv |
| Klasik en iyi → BERTurk (T02) | G091-010 → T02 | 0.6571 → 0.6922 (+0.0351) | 0.3324 → 0.3905 | transformer_comparison.csv |
| BERTurk sınıf ağırlıklı kayıp | T01 → T02 | 0.6513 → 0.6922 (+0.0409) | 0.2884 → 0.3905 | transformer_comparison.csv |
| Füzyon (T02 + G091-010) | T02 → T04 | 0.6922 → 0.6925 (+0.0003) | 0.3905 → 0.3894 | transformer_comparison.csv |

Not: Ablasyon farkları tek bölme üzerindedir; çoğunda güven aralığı yoktur. T01 ve T02 deney protokolüne göre (docs/transformer_colab.md) yalnızca sınıf ağırlıklı kayıpta farklıdır (ağırlık = (n/(3·n_c))^0,5); çalıştırma manifestlerinde başka yapılandırma farkı kayıtlı değildir. Ancak her biri tek tohumdur; G21'deki 3 tohumluk std (≈0,005) bu farktan küçük olsa da tek koşudan nedensel genelleme yapılmamalıdır. T04 füzyonu T02'ye göre +0,0003 olup ihmal edilebilir; nihai seçim T02'dir (docs/model_secimi.md).

## 8. Nihai test sonucu — kaynak doğrulaması

final_test_evaluation.json içinde etkin model: `G092-T02`. Uygulamadaki ve README'deki test değerleri (doğruluk 0,9183; Macro-F1 0,6773; Nötr F1 0,3617) yukarıdaki §2 tablosuyla birebir eşleşmelidir.
