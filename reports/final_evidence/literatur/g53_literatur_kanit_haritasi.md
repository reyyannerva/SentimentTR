# G53 — Literatür kanıt haritası (anlatı DEĞİL; öğrenci kendi metnini yazacaktır)

Bu dosya rapor anlatısı içermez. Ana literatür tablosu G31'de hazırlanmıştır ve yeniden üretilmemiştir:
`docs/literatur_incelemesi.md` + `reports/metrics/g31_literatur_karsilastirma.csv` (21 kayıt, 25 sütun, her satırda
`dogrulama_duzeyi`). Model/teknik kaynakları için ek: `docs/g37_literatur_arastirmasi.md`, `reports/metrics/g37_literatur.csv`.
G53'te eklenen: vize önerisindeki üç kaynağın künye doğrulaması ve iddia→kaynak haritası.

## 1. Doğrulama düzeyleri

| Düzey | Anlamı | Raporda kullanım |
|---|---|---|
| A — Künye doğrulandı | Yazar, başlık, yayın yeri, cilt/sayfa, DOI resmî dizinde (ACL Anthology, Cambridge, JMLR) görüldü | Atıf yapılabilir; sayısal bulgu için tam metin okunmalı |
| B — Özet doğrulandı | Bulgu cümlesi resmî özetten | Nitel atıf; sayılar tam metinden teyit edilmeden kullanılmamalı |
| C — Arama özeti | Yalnızca arama motoru özeti / ikincil kaynak | Kullanılmamalı veya "doğrulanmadı" diye belirtilmeli |
| D — Model kartı / yazılım | Hugging Face / Zenodo / proje sayfası | Yazılım/model atıfı olarak |

## 2. Vize önerisindeki kaynaklar (G53'te 2026-12-13 tarihinde künye düzeyinde doğrulandı)

| Kaynak | Künye | Düzey | Doğrulama yeri |
|---|---|---|---|
| Pang, Lee, Vaithyanathan (2002). Thumbs up? Sentiment classification using machine learning techniques | EMNLP 2002, s. 79–86. doi:10.3115/1118693.1118704 | A (+ B: NB/MaxEnt/SVM duygu sınıflandırmada konu sınıflandırmasından düşük başarımlı) | [ACL Anthology W02-1011](https://aclanthology.org/W02-1011/), [arXiv cs/0205070](https://arxiv.org/abs/cs/0205070) |
| Dehkharghani, Yanıkoğlu, Saygın, Oflazer (2017). Sentiment analysis in Turkish at different granularity levels | Natural Language Engineering 23(4), 535–559. doi:10.1017/S1351324916000309 | A (+ B: film yorumlarında ikili/üçlü görevlerde %60–79 doğruluk — kurum deposu özeti) | [Cambridge Core](https://www.cambridge.org/core/product/15972A861937BBAFE2626BAE2CDE06F2), [Sabancı deposu](https://research.sabanciuniv.edu/id/eprint/30626/) |
| Pedregosa vd. (2011). Scikit-learn: Machine Learning in Python | JMLR 12(85), 2825–2830 | A | [JMLR](https://jmlr.org/papers/v12/pedregosa11a.html) |
| Kaggle veri seti (alpsencerzdemir) Trendyol Product Reviews and Ratings | Kaggle, sürüm 1 | D — G02'de sayfa üzerinden MIT lisansı görüldü; G40'ta sayfaya yeniden erişilemedi | `docs/veri_kaynagi_ve_dogrulama.md` |

## 3. İddia → kaynak haritası

| Rapordaki olası iddia | Desteği | Tür | Not |
|---|---|---|---|
| Duygu sınıflandırması klasik ML ile yapılabilir, ancak konu sınıflandırmasından zordur | Pang vd. 2002 | Literatür (A/B) | Film yorumu, İngilizce; doğrudan karşılaştırma değil |
| Türkçe eklemeli yapı ve olumsuzlama duygu analizini zorlaştırır | Dehkharghani vd. 2017 | Literatür (A/B) | Sayısal karşılaştırma yapılmamalı (farklı veri) |
| Kelime vs karakter TF-IDF (araştırma sorusu) | Kendi deneyimiz: `reports/metrics/k2_word_char_test.csv` | Proje kanıtı | Karakter n-gram bu veride Macro-F1'i iyileştirmedi (tek bölme) |
| Sınıf ağırlıklandırma azınlık sınıflarına yardım eder | Kendi deneyimiz (E01→E02, T01→T02) + Cui vd. 2019 (G31 T02 satırı) | Proje + literatür | `g45_metrik_tablolari.md` §7 |
| Transformer (BERTurk) klasik modellerden daha iyi Macro-F1 verdi | Kendi deneyimiz: validation +0,035, test 0,6773 vs 0,6522 | Proje kanıtı | Schweter 2020 (BERTurk, D) model atfı |
| Sıcaklık ölçekleme kalibrasyonu | Guo vd. 2017 (G31 T09, A) + `reports/metrics/g23_kalibrasyon.json` | Literatür + proje | Yeni kalibrasyon test kümesinde değerlendirilmedi |
| Trendyol yorumlarıyla BERTurk ~%91 doğruluk | Özden 2026, Teke vd. 2025 (G31 L02/L05) | B | **Farklı veri setleri** — sonuçlarımızla doğrudan kıyaslanmamalı |
| Bu veri setini kullanan hakemli çalışma vardır | — | — | **Bulunamadı** (G31 §2). İddia edilmemeli |
| Doğruluk dengesiz veride yanıltıcıdır | Kendi deneyimiz: E00 doğruluk 0,896 / Macro-F1 0,315 | Proje kanıtı | Ek literatür atfı isteğe bağlı |

## 4. Raporda yapılmaması gerekenler (literatür)

- Tam metni okunmayan makalelerden sayısal sonuç aktarmak (düzey B/C).
- Farklı veri setlerindeki doğruluk değerlerini SentimentTR ile "daha iyi/kötü" diye sıralamak.
- Lisansı doğrulanmamış model/verileri kullanılmış gibi sunmak.
