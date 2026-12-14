# G31 — Literatür İncelemesi

Makine tarafından okunabilir tablo: [`reports/metrics/g31_literatur_karsilastirma.csv`](../reports/metrics/g31_literatur_karsilastirma.csv)
(21 kayıt, 25 sütun; her satırda bir **doğrulama düzeyi** sütunu bulunur).

## 1. Yöntem ve dürüstlük notu

**Tarama yöntemi:**

- Bu oturumda web araması yapıldı. Aranan kaynaklar: Google Scholar dizinli yayınlar, DergiPark, arXiv, MDPI,
  Springer, Hugging Face model ve veri kartları, Kaggle.
- Ayrı ajan veya alt ajan kullanılmadı. Sayfa getirme aracı da kullanılmadı.
- Bu yüzden çoğu makale yalnızca **özet, künye veya arama özeti düzeyinde** doğrulandı.

**Doğrulama düzeyleri:**

| Düzey | Anlamı |
|---|---|
| Künye + kayıt çevrimiçi doğrulandı | Başlık, yazar, yayın yeri ve kimlik aramada birebir görüldü (ör. Balanced Softmax, Logit Adjustment). |
| Özet doğrulandı | Bulgu cümlesi özetten alındı; sayısal tablolar tam metinden okunmadı. |
| Künye bilinen kaynak | Yöntem makaleleri; künye bilinen kayıtlardan, tam metin bu oturumda açılmadı. |
| Doğrulanmadı | Sayı yalnızca arama özetinde göründü; rapora sonuç olarak **alınmadı**. |

**Uydurma yok.** Tam metni okunmayan hiçbir sayısal değer "doğrulanmış" olarak sunulmaz. Bazı kaynaklar çelişkili:

- Teke vd. tam metninde BERTurk doğruluğu 0,96 görünüyor.
- Aynı çalışmanın özet sayfasında 0,95 yazıyor.
- Bu çelişki tabloda açıkça belirtildi.

## 2. Aynı veri setini kullanan çalışmalar

**Hedef veri seti:**

- Kaggle *Trendyol Product Reviews and Ratings Dataset*, yazarı `alpsencerzdemir`.
- Satır başına ürün adı, puan (1–5) ve yorum metni.
- Bizdeki yerel kopya 110.180 satır.

| Aday | Sonuç |
|---|---|
| Kaggle `sedayazici` "Trendyol Ürün Yorumları Duygu Analizi" (73.392 kayıt; 59.956 / 11.861 / 1.363 + 212 fazlalık) | Bizim veri setimizle **aynı olduğu doğrulanamadı**. Boyutu ve sınıf dağılımı farklı (bizde %89,8 / %5,4 / %4,8 ve Nötr payı çok daha yüksek). Bir arama özeti bunun Özdemir veri setinden türediğini söylüyor; bu iddia doğrulanmadı. |
| Teke vd. (2025), AKÜ FEMÜBİD | 6 kategoride 73.392 Trendyol yorumu kullanıyor; sayı `sedayazici` setiyle aynı. Bizim setimizle aynı olduğu **gösterilemez**. |
| GitHub `serappyucell/turkish-ecommerce-sentiment-analysis` | Akademik yayın değil. 500 yorumluk ayrı bir Trendyol test kümesi; metin–yıldız uyumsuzluğu fikri bizim R15 ile ilgili. |
| Hugging Face `Doukan/trendyol-turkish-product-reviews` (582 bin+, CC-BY-NC-4.0) | Ayrı veri seti; **kullanılmaz** (§2 veri kısıtı). |

**Sonuç:**

- Bu veri setini (alpsencerzdemir, 110.180 satır) kullandığı doğrulanan **hakemli bir çalışma bulunamadı**.
- Doğrudan karşılaştırılabilir bir literatür sonucu yoktur.
- Protokolleri farklı olduğu için Trendyol'u kullanan diğer çalışmaların skorları bizim Macro-F1 değerlerimizle yan yana
  "karşılaştırma" olarak sunulmaz.

## 3. Öne çıkan bulgular ve SentimentTR'ye etkisi

1. **Literatürdeki yüksek skorların büyük kısmı dengeli veriden gelir.**
   - TRSAv1 sınıf başına 50.000 yorumla tam dengelidir.
   - Özbay vd. (2026) 183.333 yorumluk dengeli ve LLM ile etiketlenmiş bir veri kullanır.
   - Dengeli veride Nötr F1 doğal olarak yüksektir. Bir model kartı, TRSAv1 üzerinde Nötr F1 ≈ 0,75 bildiriyor; bu hakemli
     değildir ve yalnızca bağlam bilgisidir.
   - Bizim doğal dağılımlı verimizde Nötr payı %4,8'dir ve etiketler yıldızdan türetilir; skorlar doğrudan kıyaslanamaz.
2. **Nötr zorluğu bilinen bir alan sorunudur.** Özden (2026) ve Karakaş & Şimşek (2026), BERTurk dahil bütün modellerin
   Nötr sınıfında zorlandığını bildiriyor. İkinci çalışma, LLM'lerin Nötr yorumları diğer sınıflara yığdığını gösteriyor.
   Bu, LLM etiketi kullanmama kararını da destekler.
3. **Alt örnekleme bedelsiz değildir.** Teke vd.'de alt örnekleme doğruluğu düşürdü (0,96 → 0,93; değer tam metinden
   okunmadı). Bu yüzden saf alt örnekleme (B03) yerine ılımlı hibrit örnekleme (B05, α = 0,5) öncelikli.
4. **Sınıf dengesi ve veri çeşitliliği, sözlük genişletmeden daha etkilidir** (Özbay vd., 2026, özet). Bu yüzden 128k
   sözlüklü kodlayıcıdan (E01) büyük bir kazanç beklenmez; yine de ucuz ve ilkeli bir deney olarak öncelik 1'de.
5. **Veri setleri arasında aktarım zayıftır** (Çakıcı vd., 2024/2025). Başarım, hedef metnin özelliklerine güçlü
   biçimde bağlıdır.

## 4. Aktarılan teknikler (yalnızca yöntem; dış veri yok)

| Teknik | Kaynak | Deney |
|---|---|---|
| Focal kayıp | Lin vd., ICCV 2017 | C02, C04 |
| Class-Balanced kayıp (etkin örnek sayısı) | Cui vd., CVPR 2019 | C03, C04 |
| Balanced Softmax | Ren vd., NeurIPS 2020 | C05 |
| Logit ayarı (eğitim içi ve sonradan) | Menon vd., ICLR 2021 | C06, C07 |
| Etiket yumuşatma | Szegedy vd. 2016; Müller vd. 2019 | C08, C09 |
| Generalized CE (gürültüye dayanıklı) | Zhang & Sabuncu, NeurIPS 2018 | C10 |
| CORAL ordinal regresyon | Cao vd., PRL 2020 | G01, G02 |
| Confident Learning (etiket değiştirmeden ağırlık) | Northcutt vd., JAIR 2021 | I01, I02 |
| Sıcaklık ölçekleme | Guo vd., ICML 2017 | G23 / G32 |
| Katman bazlı öğrenme oranı azaltımı | Sun vd., CCL 2019 | D01 |
| Alternatif Türkçe kodlayıcılar | dbmdz BERTurk 128k, Türkçe ELECTRA (MIT) | E01, E02 |

**Kullanılmayanlar:**

- TRSAv1 ve diğer dış veriler: veri kısıtı gereği yalnızca yöntem fikri alındı, veri kullanılmadı.
- Duyguya önceden ince ayarlanmış dış model ağırlıkları: birincil aday yapılmadı.

## 5. Bulunan ama incelenmeyen kaynaklar

- TrGLUE ve SentiTurca (arXiv 2512.22100).
- RoBERTurk (arXiv 2401.03515).
- SindBERT (arXiv 2510.21364).
- TurkishBERTweet (arXiv 2311.18063).

Lisans ve sürümleri doğrulanmadı; deney adayı yapılmadı. `ytu-ce-cosmos` Türkçe BERT de lisansı doğrulanmadığı için
indirilmedi.

## 6. Kaynakça (doğrulama düzeyiyle)

- Aydoğan, M., Kocaman, V. (2023). TRSAv1: A new benchmark dataset for classifying user reviews on Turkish e-commerce
  websites. *Journal of Information Science*, 49(6), 1711–1725. *(künye doğrulandı)*
- Teke vd. (2025). BERTurk-Based Sentiment Analysis on E-Commerce Multi Domain Product Reviews. *AKÜ FEMÜBİD*.
  https://dergipark.org.tr/en/pub/akufemubid/issue/91887/1537513 *(özet doğrulandı; sayılar çelişkili)*
- Karakaş, S., Şimşek, Y. (2026). Do We Still Need Fine Tuning? Turkish Sentiment Analysis in the Era of Large Language
  Models. arXiv:2606.29614 *(ön baskı; özet doğrulandı)*
- Özden, C. (2026). Green Sentiment Analysis in E-Commerce Reviews. *Black Sea Journal of Engineering and Science*, 9(2),
  826–834. *(özet doğrulandı)*
- Özbay, E., Altunbey Özbay, F., Özer, A. B. (2026). A Unified AI Framework for Turkish E-Commerce Review Analysis.
  *Applied Sciences*, 16(12), 5849. https://doi.org/10.3390/app16125849 *(özet doğrulandı)*
- Çakıcı, Ş., Karaduman, D., Çırlan, M. A., Hürriyetoğlu, A. A Cross-Validation Study of Turkish Sentiment Analysis
  Datasets and Tools. arXiv:2412.05964; *Language Resources and Evaluation* (2025), doi:10.1007/s10579-025-09869-6
  *(özet doğrulandı)*
- Yıldırım, S. (2024). Fine-tuning Transformer-based Encoder for Turkish Language Understanding Tasks. arXiv:2401.17396
- Ren, J. vd. (2020). Balanced Meta-Softmax for Long-Tailed Visual Recognition. *NeurIPS 2020*. arXiv:2007.10740
  *(çevrimiçi doğrulandı)*
- Menon, A. K. vd. (2021). Long-tail learning via logit adjustment. *ICLR 2021*. arXiv:2007.07314 *(çevrimiçi doğrulandı)*
- Lin, T.-Y. vd. (2017). Focal Loss for Dense Object Detection. *ICCV*. arXiv:1708.02002
- Cui, Y. vd. (2019). Class-Balanced Loss Based on Effective Number of Samples. *CVPR*. arXiv:1901.05555
- Szegedy, C. vd. (2016). Rethinking the Inception Architecture for Computer Vision. *CVPR*. arXiv:1512.00567
- Müller, R., Kornblith, S., Hinton, G. (2019). When Does Label Smoothing Help? *NeurIPS*. arXiv:1906.02629
- Zhang, Z., Sabuncu, M. R. (2018). Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels.
  *NeurIPS*. arXiv:1805.07836
- Cao, W., Mirjalili, V., Raschka, S. (2020). Rank consistent ordinal regression for neural networks.
  *Pattern Recognition Letters*. arXiv:1901.07884
- Northcutt, C., Jiang, L., Chuang, I. (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. *JAIR*.
  arXiv:1911.00068
- Guo, C. vd. (2017). On Calibration of Modern Neural Networks. *ICML*. arXiv:1706.04599
- Sun, C. vd. (2019). How to Fine-Tune BERT for Text Classification? *CCL*. arXiv:1905.05583
- Conneau, A. vd. (2020). Unsupervised Cross-lingual Representation Learning at Scale. *ACL*. arXiv:1911.02116
- Schweter, S. (2020). BERTurk — BERT models for Turkish. Zenodo. doi:10.5281/zenodo.3770924 *(model kartı; MIT etiketi
  doğrulandı)*

> Akademik raporda tam metni okunmayan kaynakların sayısal sonuçları kullanılmadan önce PDF'ten doğrulanmalıdır
> (bkz. kalan işler listesi).
