# G37 — Bilimsel model seçim protokolü

Bu protokol deneyler **koşturulmadan önce** yazılmıştır ve G33 terfi ölçütlerini değiştirmez. Kodda karşılıkları:
`sentimenttr.lab.registry` (planlayıcı), `sentimenttr.lab.metrics` (`paired_bootstrap`, `mcnemar`, `holm`,
`pareto_front`, `promotion_check`), `sentimenttr.lab.importer.import_results` (yerel nihai karar).

## 1. Veri kullanım kuralları
| Küme | Ne için | Ne için asla |
|---|---|---|
| fit (66.968) | ağırlık öğrenme; yumuşak hedef ve veri haritası yalnız buradan | — |
| dev (7.441, grup-ayrık) | kontrol noktası, erken durma, pilot sıralaması, sıcaklık, ofset, λ, topluluk ağırlığı, üst-öğrenici | — |
| validation (15.949) | aday karşılaştırması ve terfi denetimi (bir kez, uydurmasız) | eşik/ağırlık uydurma |
| özgün test | — | **hiçbir şey** (pakette yok) |

Validation daha önce G092–G36 boyunca çok kez kullanıldığı için tüm validation sayıları **geliştirme sonucu**dur;
yeniden bölüntüden "bağımsız test" iddia edilmez.

## 2. Aşamalar
1. **Pilot** (fit %35, 2 epok, tohum 42): tüm adaylar aynı alt küme ve adım bütçesiyle; **dev Macro-F1** ile sıralanır,
   her aileden en çok 2 aday (çeşitlilik). Pilot yalnızca A00-P ile karşılaştırılır.
2. **Tam eğitim**: en iyi k pilot + A00 (aynı tam bütçe). A00, T02 tarifinin kontrollü tekrarıdır.
3. **Birleşim** (L01…): tam eğitimde dev'de ≥ +0,005 kazandıran ve hiçbir sınıf F1'ini > 0,02 düşürmeyen **farklı
   eksenlerdeki** faktörler artımlı birleştirilir (ablasyon zinciri). Geçersiz birleşim (ör. çift yeniden dengeleme) atlanır.
4. **Tohum**: dev'de en iyi aday ve A00 eşleştirilmiş tohumlarla (43/44[/45]); ortalama ± std raporlanır.

## 3. Karar kuralları ve topluluklar
Ofsetler, sıcaklık, Nötr uzmanı λ'sı, topluluk ağırlıkları ve üst-öğrenici **yalnızca dev'de** uydurulur; validation'da bir
kez ölçülür. Ofset uydurması grup-bootstrap ortalamalı skorla yapılır ve eşitlikte en küçük müdahale seçilir. Önceki
çalışmada sonradan logit ayarı kazanç vermediği için bu kurallar tek başına terfi gerekçesi değildir. Seçici tahmin
(risk–kapsam) ana metriklerden ayrı raporlanır; ana metrikler her zaman tüm örneklerde hesaplanır.

## 4. İstatistik
- Eşleştirilmiş **grup** bootstrap (birim = metin grubu, 2.000 tekrar): ΔMacro-F1 ve sınıf ΔF1, %95 yüzdelik GA,
  tek yönlü p = P(Δ ≤ 0).
- Çoklu karşılaştırma: **Holm** (T02'ye karşı tüm tam eğitim adayları).
- McNemar (kesin binom) yalnızca doğruluk farkı içindir; Macro-F1 testi değildir.
- QWK için grup bootstrap GA. Tohum ortalaması ± std.

## 5. Terfi ölçütleri (hepsi gerekli; ölçülmeyen geçmiş sayılmaz)
| Ölçüt | Eşik |
|---|---|
| validation Macro-F1 | ≥ max(0,6922; T02 yeniden hesap) + 0,01 |
| sınıf F1 düşüşü | her sınıf için ≤ 0,01 |
| dengeli doğruluk | ≥ T02 |
| istatistik | grup bootstrap GA alt sınırı > 0 **ve** Holm p < 0,05 |
| dev tutarlılığı | dev Macro-F1 > T02 dev (0,6939) |
| kalibrasyon | sıcaklık sonrası ECE ≤ 0,05 |
| gecikme | CPU ≤ 60 ms/yorum (yerelde ölçülür) |
| boyut | ≤ 1,5 GB |

## 6. Çok hedefli seçim
Pareto önü: büyük iyi — Macro-F1, en düşük sınıf F1, sınıf F1'leri, accuracy, BA; küçük iyi — ECE (TS), genelleme açığı,
gecikme, boyut. Ölçülmemiş değer en kötü değer sayılır. Terfi ölçütlerini geçen birden çok aday varsa Pareto önündeki,
validation Macro-F1'i en yüksek ve tohum std'si küçük olan seçilir; eşitlikte daha ucuz model.

## 7. Varsayılan karar
Hiçbir aday tüm ölçütleri geçmezse **G092-T02 korunur**. Defter ve içe aktarıcı dağıtımı otomatik değiştirmez; değişiklik
ayrı, açık bir kullanıcı kararı gerektirir.
