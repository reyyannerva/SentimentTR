# G37 — Literatür araştırması (06 defteri için)

**Kapsam.** Nötr ve Olumsuz sınıfı iyileştirebilecek, bu veri kısıtlarıyla (yalnız Trendyol veri seti, dış veri/sentetik
metin/yeniden etiketleme yok) uygulanabilir teknikler. Makine okunur tablo: `reports/metrics/g37_literatur.csv`.

## Doğrulama düzeyi — açık beyan

- **Hiçbir makalenin tam metni bu çalışmada okunamadı.** Ajan/alt ajan kullanımı yasaktı ve doğrudan sayfa okuma aracı
  yoktu; bilgiler web araması özetlerinden, arXiv/yayıncı kayıtlarından, model kartı ve resmi kod deposu
  açıklamalarından alındı.
- Bu nedenle tüm hiperparametreler **başlangıç noktasıdır**; defterde pilotla sınanır.
- Bir kaynakta çelişki görüldüğünde (TabiBERT sözlük boyutu 50.176 / 50.368; TabiBench skoru sürümler arasında farklı)
  çelişki tabloda yazılıdır, biri seçilip doğruymuş gibi sunulmaz.
- Bu veri setini (Kaggle: Trendyol Product Reviews and Ratings) doğrudan kullanan hakemli bir yayın **doğrulanamadı**
  (Kaggle sayfası erişilemedi; aramada çıkan benzer adlı setlerle bağlantı kanıtlanamadı). Bu yüzden literatür
  sayılarıyla doğrudan karşılaştırma yapılmaz.

## Bulgular ve projeye etkisi

### 1. Dengesizlik: kayıp ve örnekleme
- **LDAM-DRW** (Cao vd., NeurIPS 2019; arXiv:1906.07413). Azınlık sınıflarına daha büyük marj, Δ_c ∝ n_c^(-1/4);
  resmi kodda en büyük marj 0,5 ve ölçek s = 30. DRW: ağırlıklar eğitimin sonunda açılır. → **C03** (kosinüs başlık,
  etkin örnek ağırlığı, DRW eğitimin %67'sinden sonra), **C10** (yalnız DRW).
- **Balanced Softmax / logit ayarı** (Ren vd. 2020; Menon vd. ICLR 2021). Önsel log π_c logitlere eklenir. → **C02** (Balanced Softmax). Genel τ'lu logit ayarlı kayıp kodda var ve test edildi; τ=1'de C02 ile özdeş olduğundan ayrı aday yapılmadı.
  Önceki çalışmada *sonradan* logit ayarı kazanç vermemişti (G21/G32); burada **eğitim içi** sürüm sınanır.
- **Ertelenmiş örnekleme (DRS)** ve ılımlı hedefler. Teke vd. (2025, Trendyol, önceki G31 incelemesi) alt örneklemenin
  doğruluğu düşürdüğünü bildirdi → tam denge değil, 70/15/15–60/20/20 ve hibrit/sınıf-farkında yöntemler öncelikli.

### 2. Gürültülü etiket
- **SCE** (Wang vd., ICCV 2019; arXiv:1908.06112): α·CE + β·RCE; RCE = −A(1−p_y). α/β değerleri yalnızca bir yeniden
  üretim deposundan görülebildi (CIFAR-10 α=0,1 β=1; CIFAR-100 α=6 β=1). A sabiti tam metinden doğrulanamadı; kodda A=−4
  bir ölçek olarak kullanılır ve bu açıkça belirtilmiştir. → C08.
- **GCE** (Zhang & Sabuncu 2018). q→0 CE'ye, q=1 MAE'ye yaklaşır (birim testle doğrulandı). → C09 (öncelik 4).
- **Veri haritası** (Swayamdipta vd., EMNLP 2020). Güven/değişkenlik bölgeleri. Projede bölgeler **sınıf içi**
  yüzdeliklerle tanımlandı (proje uyarlaması: aksi hâlde Nötr toptan "zor" sayılırdı). → I04, I05.
- **Güvenli öğrenme** (Northcutt vd., JAIR 2021). cleanlab kurulu değildi; yöntem projede yeniden uygulandı. Yerel
  sonuç (G19 OOF, fit): işaretlenme oranı Olumsuz 0,213 · Nötr 0,241 · Olumlu 0,099 → kayıt silinmez, yalnız I02/I03 sinyali.

### 3. Temsil öğrenmesi
- **SupCon** (Khosla vd., NeurIPS 2020; arXiv:2004.11362) ve ince ayarda **CE+SCL** (Gunel vd., ICLR 2021;
  arXiv:2011.01403). τ=0,1 görüntü sınıflamasında bildirilen en iyi değerdir; NLP'ye doğrudan aktarılmaz. Projeye özgü
  ek: aynı metin grubundaki kayıtlar pozitif/negatif kümelerinden çıkarılır. → H01–H04.

### 4. Sıralı yapı ve çok görev
- **CORN** (Shi, Cao, Raschka; Pattern Anal. Appl. 2023; arXiv:2111.08851; DOI 10.1007/s10044-023-01181-9) → G01, G06.
- **CORAL** (Cao, Mirjalili, Raschka 2020) → G05.
- **Etiket dağılımı öğrenmesi** (Gao vd., IEEE TIP 26(6) 2017; DOI 10.1109/TIP.2017.2689998) → G02 (σ=0,75 proje seçimi).
- **Belirsizlik tabanlı görev ağırlığı** (Kendall, Gal, Cipolla, CVPR 2018; arXiv:1705.07115) → G03.

### 5. İnce ayar kararlılığı ve düzenlileştirme
- Mosbach vd. (ICLR 2021; arXiv:2006.04884): daha uzun eğitim ve küçük LR kararlılığı artırır. T02'nin en iyi dev skoru
  son adımda olduğu için **E07** (4 epok, kosinüs) bu bulguyla tutarlı bir sınamadır.
- R-Drop (Liang vd., NeurIPS 2021; arXiv:2106.14448; α=5 makine çevirisinde) → E04 (α=1).
- Multi-sample dropout (Inoue 2019; arXiv:1905.09788) → E03. LLRD (Sun vd. 2019) → E01.

### 6. Türkçe kodlayıcılar
| Model | Kaynak | Lisans | Boyut | Not |
|---|---|---|---|---|
| BERTurk 32k cased (T02) | dbmdz | MIT | ≈110M | referans |
| BERTurk 128k cased | dbmdz | MIT | ≈184M | D01 |
| Türkçe ELECTRA base | dbmdz | MIT | ≈110M | D02 (farklı ön eğitim hedefi) |
| **TabiBERT** | boun-tabilab; arXiv:2512.23065 | Apache-2.0 | ≈149M | ModernBERT, 8k bağlam; TabiBench'te BERTurk'e +1,62 (sürümler arasında çelişkili skorlar) → **D03, öncelik 1** |
| Cosmos Turkish BERT (uncased) | ytu-ce-cosmos; arXiv:2307.14134 | MIT | ≈110M | D04; I→ı elle |
| XLM-R base | FacebookAI | MIT | ≈278M | D05, düşük öncelik |

ModernBERT-TR yalnızca bir ön baskı olarak görüldü; Hugging Face bağlantısı bulunamadığı için aday yapılmadı. Duygu için
ince ayarlı dış modeller (ör. TRSAv1 ile eğitilmiş olanlar) dış etiketli veri yasağı nedeniyle **aday değildir**.

### 7. Yıldız–metin uyumsuzluğu (bağlam)
Arama özetlerine göre: ~%20 tutarsızlık (arXiv:1708.04968), %18,6 uyumsuzluk (2606.25518), anotatör uyumu κ=0,66 ve
Nötr'ün en zayıf sınıf olması (2607.11873, 2609.19151). Öcal (2025, SAUCIS) Türk e-ticaret yorumlarında yıldız ile metin
arasındaki farkı inceler; Trendyol/3★ işleme biçimi doğrulanamadı. **Yerel ölçüm** (bu proje): fit kümesinde 204 duygu
çelişkili grup (2.850 kayıt); kâhin üst sınırı validation Nötr duyarlılığı 0,911.

## Nötr sınıf için en umut verici teknikler (yerel kanıta göre gerekçeli)

1. **Girdi uyumu (P01, cased)** — ucuz, hiçbir sınıfı bastırmaz; T02'nin bir uyumsuzluğunu giderir.
2. **Ilımlı dengeleme + ağırlıksız kayıp (B05, B02)** ve **önsel düzeltmeli kayıplar (C02, C03)** — karar sınırını
   doğrudan Nötr lehine kaydırır; risk Olumlu kesinliği.
3. **Grup-içi yumuşak hedef (I01)** — Nötr'ün çelişki oranı diğer sınıfların 2–4 katı (0,080 vs 0,018/0,042).
4. **Sıralı yardımcı görev (G01/G02)** — 3★'ı 2★ ve 4★ ile komşu olarak öğretir; zıtlık bağlacı Nötr kaldıracı 2,6.
5. **Farklı kodlayıcı (D03 TabiBERT)** — hem tek model hem topluluk çeşitliliği için.

Bunlar **hipotezdir**; hiçbiri bu çalışmada GPU'da sınanmadı.
