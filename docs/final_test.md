# G10 — Bağımsız Test Değerlendirmesi

> Bağımsız test bölümü (15.946 kayıt) bu adımda **ilk ve tek kez** kullanıldı. Model, eşik, kalibrasyon ve
> ön işleme kararları test sonuçlarından önce dondurulmuştu (commit `fcb4db7`). Test sonuçlarına göre hiçbir
> model değiştirilmedi.

## Protokol

- Test okunmadan önce iki doğrulama yapıldı:
  - Nihai model kaydındaki dokuz artefaktın SHA-256 özetleri.
  - Bölme fingerprint'i (`4aa0b26a…`).
- Model **G092-T02** (sınıf ağırlıklı BERTurk) CPU'da fp32 ile çalıştırıldı. Hızı 35 metin/sn oldu (toplam
  455 sn).
- Ön işleme validation ile aynıdır: G04 `clean_text` ve @kullanıcı maskesi.
- Güven aralıkları için metin grubu düzeyinde bootstrap kullanıldı (2.000 yineleme, seed 42).
- G091-010 ve çoğunluk tabanı yalnızca **ikincil referans** olarak ölçüldü; seçimi etkilemez.
- Satır düzeyindeki tahminler metin içermez ve yalnızca Git dışı `artifacts/evaluation/g10/` dizininde
  tutulur.

## Sonuçlar

| Metrik | Validation | **Bağımsız test** | Test %95 GA |
|---|---:|---:|---|
| Accuracy | 0,9216 | **0,9183** | 0,912–0,924 |
| Balanced accuracy (= Macro recall) | 0,7065 | **0,6941** | – |
| Macro precision | 0,6809 | **0,6634** | – |
| **Macro-F1** | 0,6922 | **0,6773** | 0,659–0,695 |
| Weighted-F1 | 0,9250 | **0,9221** | – |
| F1 Olumsuz | 0,719 | **0,704** | 0,681–0,728 |
| F1 Nötr | 0,391 | **0,362** | 0,314–0,416 |
| F1 Olumlu | 0,967 | **0,966** | 0,963–0,969 |

Test sınıf bazında sonuçları:

| Sınıf | Precision | Recall | F1 | Destek |
|---|---:|---:|---:|---:|
| Olumsuz | 0,689 | 0,720 | 0,704 | 886 |
| Nötr | 0,328 | 0,404 | 0,362 | 773 |
| Olumlu | 0,973 | 0,958 | 0,966 | 14.287 |

Test karışıklık matrisi (satır = gerçek sınıf, sütun = tahmin; parantez içinde satıra göre oran):

| Gerçek \ Tahmin | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Olumsuz | 638 (%72,0) | 176 (%19,9) | 72 (%8,1) |
| Nötr | 159 (%20,6) | 312 (%40,4) | 302 (%39,1) |
| Olumlu | 129 (%0,9) | 464 (%3,2) | 13.694 (%95,9) |

**İkincil referanslar (testte):**

| Model | Macro-F1 | %95 GA | Accuracy | F1 Olumsuz | F1 Nötr |
|---|---:|---|---:|---:|---:|
| G091-010 (klasik en iyi) | 0,652 | 0,633–0,671 | 0,909 | 0,653 | 0,344 |
| E00 (çoğunluk tabanı) | 0,315 | – | 0,896 | 0,000 | 0,000 |

## Güvenilirlik

- Ham softmax olasılığının ECE değeri 0,030; dev ayrımında fit edilen izotonik kalibrasyon sonrası 0,012.
- Güven düzeyi eşikleri G09'da belirlendi; testte değiştirilmedi:

| Güven düzeyi | Eşik | Test payı | Gerçekleşen doğruluk |
|---|---|---:|---:|
| Yüksek | ≥ 0,85 | %86,3 | 0,967 |
| Orta | 0,65–0,85 | %4,3 | 0,752 |
| Düşük | < 0,65 | %9,4 | 0,546 |

Güven düzeyi, hatalı tahminleri ayırt etmede işe yarar bir sinyaldir. Düşük güvenli tahminler insan
incelemesine yönlendirilmelidir.

## Yorum

- Testteki Macro-F1 validation'dan 0,015 düşüktür. Bu fark, validation'ın 75'ten fazla yapılandırmanın
  karşılaştırılmasında kullanılmasından beklenen iyimserlikle tutarlıdır. Fark güven aralıkları içindedir.
- BERTurk testte de klasik en iyi modelin önündedir (0,677 / 0,652). Bu, validation'daki üstünlüğün seçim
  yanlılığından kaynaklanmadığını destekler.
- Nötr F1 (0,362), 0,40 hedefinin altındadır. Nötr hataları iki yöne neredeyse eşit dağılır (%21 Olumsuz,
  %39 Olumlu). Bu tablo, 3 yıldızın metin düzeyinde tek ve tutarlı bir "nötr duygu"ya karşılık gelmediği
  bulgusuyla uyumludur.
- Macro-F1 ≥ 0,70 ve Nötr F1 ≥ 0,40 hedefleri testte **karşılanmadı**. Accuracy ≥ 0,92 hedefi sınırda
  kaldı (0,918). Olumsuz F1 ≥ 0,70 hedefi karşılandı (0,704).

Çıktılar:

- `reports/metrics/final_test_evaluation.json`
- `reports/metrics/final_test_comparison.csv`
- `reports/figures/g10/` (PNG ve SVG)
