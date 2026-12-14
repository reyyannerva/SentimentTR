# G32 — Başarımın ~0,69 Macro-F1 Civarında Doyma Nedenleri

**Kanıt dosyaları:**

- [`reports/metrics/g32_tani.json`](../reports/metrics/g32_tani.json) (`python -m sentimenttr.research.diagnostics`).
- [`g30_celiskili_kayitlar.json`](../reports/metrics/g30_celiskili_kayitlar.json).
- [`g19_etiket_kalitesi.json`](../reports/metrics/g19_etiket_kalitesi.json).
- [`g21_model_gelistirme.json`](../reports/metrics/g21_model_gelistirme.json).

**Kullanılan veri:**

- Yalnızca kayıtlı logitler ve dev / validation kullanıldı. Özgün test okunmadı.
- "Validation" daha önce model seçiminde kullanıldığı için sonuçlar **geliştirme sonucudur**.

> 0,69 **kanıtlanmış bir üst sınır değildir**. Aşağıdakiler, bu düzeyin neden zor aşıldığına dair kanıtlardır.

## 1. Sınıf dengesizliği

| | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Eğitim (fit) | 3.718 | 3.249 | 60.001 |
| Validation | 887 | 774 | 14.288 |
| Özgün test | 886 | 773 | 14.287 |

**Oranlar ve T02 tahminleri:**

- Çoğunluk / azınlık oranı 18,5.
- T02 validation tahmin dağılımı 895 / 957 / 14.097; gerçek dağılıma yakın.
- Yani sınıf ağırlıklı CE önseli zaten düzeltmiş. Model çoğunluğa yığılmıyor.

**T02 karışıklık matrisi (validation; satır gerçek, sütun tahmin):**

| | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Olumsuz | 641 | 171 | 75 |
| Nötr | 134 | **338** | 302 |
| Olumlu | 120 | 448 | 13.720 |

**Okuma:**

- Nötr hataları çoğunlukla Olumlu yönünde (302), daha az Olumsuz yönünde (134).
- Yanlış Nötr tahminlerinin 448'i gerçek Olumlu kayıtlardan geliyor.
- Nötr kesinliği 0,353. Olumlu sınıfın %3'ü bile, Nötr'ün tamamından büyük bir yanlış pozitif kütlesi yaratır.
- **Taban oranı etkisi Nötr kesinliğini yapısal olarak sınırlar.**

**Sonradan karar ayarı (C07) — yalnızca dev'de seçildi:**

| Model | dev'de seçilen τ | Validation etkisi |
|---|---:|---|
| T02 | 0,1 | Macro-F1 0,6922 → 0,6894, GA [−0,006; 0] |
| R43, R44, MT, 3 tohumlu topluluk | 0 | Değişiklik yok |

**Sonuç:** Karar eşiği zaten dengede. **Eşik oynatmak kazanç vermiyor**, sorun eşik değil temsil ve etiket.

## 2. Etiket kalitesi

**Doğrulanmış:**

- Birebir aynı metne farklı etiket (bkz. [R7/M6](r7_m6_celiskili_kayitlar.md)).
  - Validation Nötr duyarlılığının metin-yalnız tavanı 0,908.
  - Nötr kayıtların %10,7'si çelişkili gruplarda.
- Confident Learning, G19 (train, 5 kat OOF): şüpheli payı Nötr %24,5, Olumsuz %21,4, Olumlu %10,0.
  - Yıldıza göre en yüksek: 2★ %33,6 ve 4★ %28,7.

**Validation Nötr profili (sözlüksel ipuçlarıyla):**

- %33,9'unda karşıtlık bağlacı var ("ama", "fakat", "ancak", "sadece"...).
- %22,4'ünde yalnızca olumlu ipucu var ("güzel", "beğendim", "teşekkür"...). Olumlu sınıfta bu oran %56,2.
- %18,9'u en çok 3 sözcük.
- Bu bulgular 3★'ın sıkça "olumlu ama çekinceli" ya da metinden ayırt edilemeyen bir memnuniyeti ifade ettiğini gösterir.

**T02 alt grup başarımı (validation):**

| Alt grup | Pay | Macro-F1 | Nötr F1 | Olumsuz F1 | Olumlu F1 |
|---|---:|---:|---:|---:|---:|
| Çok kısa (1–3 sözcük) | %19,2 | 0,661 | 0,358 | 0,661 | 0,964 |
| Kısa (4–10) | %46,6 | 0,706 | 0,421 | 0,727 | 0,971 |
| Uzun (>10) | %34,2 | 0,688 | 0,370 | 0,730 | 0,963 |
| Karşıtlık bağlacı | %13,4 | 0,649 | 0,417 | 0,632 | 0,897 |
| Olumlu + olumsuz ipucu birlikte | %2,3 | 0,623 | 0,333 | 0,583 | 0,952 |
| Olumsuzlama | %12,1 | 0,713 | 0,461 | 0,759 | 0,919 |
| Kargo / satıcı ifadesi | %11,3 | 0,688 | 0,382 | 0,709 | 0,973 |
| Emoji | %8,2 | 0,610 | 0,105 (22 Nötr) | 0,742 | 0,984 |
| Türkçe karakter yok | %7,7 | 0,648 | 0,405 | 0,583 | 0,956 |

> Bu alt gruplar düzenli ifade sezgileridir (karışık duygu, ironi veya ürün/kargo ayrımı için doğrulanmış etiket
> değildir). İroni ve alaycılık için güvenilir otomatik ölçüm yoktur; G24 sentetik testleri ayrı bir tanı kümesidir.

## 3. Overfitting ve optimizasyon

| Koşu | En iyi epok | Dev kaybının en düşük olduğu epok | Seçilen noktada izleme F1 | Validation F1 | Açık | Dev Nötr F1 aralığı |
|---|---:|---:|---:|---:|---:|---|
| T02 (GPU) | 3,0 | 2,0 | 0,841 | 0,692 | 0,149 | 0,328–0,386 |
| G21-R43 | 2,0 | 2,0 | 0,817 | 0,692 | 0,125 | 0,334–0,397 |
| G21-R44 | 2,0 | 2,0 | 0,804 | 0,684 | 0,120 | 0,378–0,401 |
| G21-MT | 2,0 | 1,5 | 0,803 | 0,695 | 0,108 | 0,330–0,395 |

**Metrik kapsamı:**

- "İzleme F1", fit kümesinden sabit 5.000 kayıtlık bir örneklemdir; tüm eğitim kümesinin F1'i hesaplanmadı.
- Dev ve izleme aynı `eval()` moduyla ve aynı metrik işleviyle ölçülür.

**Bulgular:**

- Her koşuda **dev kaybı en düşük noktasından sonra yükseliyor**. İzleme F1'i ise artmayı sürdürüyor. Bu tipik bir
  ezberleme işaretidir; 0,11–0,15 Macro-F1 açığı tutarlıdır.
- Dev Macro-F1 erken durdurmayla korunuyor. Seçim 2.–3. epokta yapılıyor.
- Validation (0,692) ile özgün test (0,677) yakın. Ancak bu yakınlık **overfitting olmadığı anlamına gelmez**; yalnızca
  seçimin dev'e aşırı uyarlanmadığını gösterir.
- Tohum değişkenliği: 3 tohumda ortalama 0,6893 ± 0,0047. Dev Nötr F1 tek bir koşu içinde bile 0,05–0,07 dalgalanıyor.
  **Azınlık sınıfı kararsızdır.** Bu yüzden tek tohumlu +0,005'lik farklar anlamlı değildir.
- Öğrenme oranı tarifi (2e-5, doğrusal, %6 ısınma) standart. Büyük bir optimizasyon hatası işareti yok.

## 4. Metin temsili

| Ölçüt | Fit | Validation |
|---|---:|---:|
| Belirteç uzunluğu medyanı / p90 / p99 / en çok | 12 / 32 / 69 / 99 | 12 / 32 / 68 / 100 |
| 72 belirteçte kesilen kayıt | %0,66 | %0,70 |
| 128 belirteçte kesilen kayıt | %0 | %0 |
| [UNK] içeren kayıt / [UNK] belirteç payı | %2,4 / %0,16 | %2,3 / %0,15 |
| Sözcük başına belirteç | 1,36 | 1,36 |
| Emoji içeren kayıt | %8,2 | %8,2 |
| Türkçe karakter içermeyen kayıt | %7,5 | %7,7 |

**Bulgular:**

- **Kesme ihmal edilebilir.** max_len 128 deneyinin (D03) beklenen değeri düşüktür; önceliği 5'e indirildi.
- Kesilen 111 validation kaydında başarım düşük (Macro-F1 0,525) ama payları %0,7.
- [UNK] oranı düşük. Emojilerin bir kısmı BERTurk sözlüğünde [UNK] oluyor.
  - Emoji alt grubunda Nötr F1 0,105, ancak yalnızca 22 Nötr kayıt var; istatistiksel olarak zayıf.
- Ön işleme eğitim ve çıkarımda aynı (`prepare_inference_texts` + `mask_mentions`, G23 ile doğrulandı).
- Türkçe karakter kaybı (ı→i vb.) olan kayıtlarda Olumsuz F1 düşük (0,583), ama kesinleştirmek için kayıt sayısı (62)
  küçük.

## 5. Teşhis

**Kesinleşen nedenler:**

1. Aynı metne farklı yıldız. Metin-yalnız Nötr duyarlılık tavanı validation'da en çok 0,908. Bu kaynak birebir
   tekrarlarla sınırlıdır.
2. Taban oranı: Olumlu sınıfın çok küçük bir yanlış Nötr payı bile Nötr kesinliğini 0,35 civarına bastırıyor.
3. Eşik ayarı kazanç getirmiyor (τ ≈ 0). Sorun karar sınırında değil.
4. Ezberleme var: izleme–validation açığı 0,11–0,15, dev kaybı 2. epoktan sonra yükseliyor.

**Güçlü destekli hipotezler:**

1. 3★ etiketleri büyük ölçüde "olumlu ama çekinceli" ya da metinden ayırt edilemeyen yorumlardır. Bu, yıldız kaynaklı
   etiket gürültüsüdür (CL şüpheli payı %24,5; ipucu profili).
2. Nötr F1'in tohumlar arası ve epoklar arası dalgalanması sınıfın az örnekli ve gürültülü olmasından kaynaklanıyor.

**Zayıf hipotezler:**

1. Emoji ve [UNK] kaybı Nötr'ü etkiliyor (kayıt sayısı az).
2. Farklı bir Türkçe kodlayıcı (128k sözlük, ELECTRA) belirgin kazanç getirir (literatür bulgusu L06 bunu zayıflatıyor).

**Bilinmeyenler (deney gerektirir):**

1. Önsel düzeltmeli kayıpların (Balanced Softmax, CB, Focal) ağırlıklı CE'ye göre Nötr kesinlik–duyarlılık dengesini
   iyileştirip iyileştirmediği (C ailesi).
2. CORAL ordinal yardımcı başlığının G21-MT'nin (CE5) ötesinde katkısı (G01).
3. Gürültülü örnek ağırlığını düşürmenin dev'de etkisi (I01).
4. Gerçek etiket gürültüsü oranı: ancak **K1 / R15 insan incelemesiyle** ölçülebilir.

**Beklenti:**

- Kesinleşen nedenler, yalnızca model değişikliğiyle Nötr F1 ≥ 0,60 ve Macro-F1 ≥ 0,80 gibi "iddialı hedeflere"
  ulaşmanın **olası olmadığını** gösterir.
- Gerçekçi beklenti: aynı protokolde +0,005 ile +0,02 Macro-F1 aralığında küçük kazanımlar.
- Bu kazanımların ancak bir kısmı istatistiksel ölçütleri geçebilir.
