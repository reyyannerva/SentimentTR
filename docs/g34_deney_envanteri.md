# G34 — Deney Envanteri ve Öncelikli Kayıt Defteri

Kodlanmış kaynak: [`src/sentimenttr/research/experiments.py`](../src/sentimenttr/research/experiments.py).

Colab paketine `experiments.json` olarak girer. Her aday, T02 tarifinden (A01) **yalnızca** belirtilen alanlarda farklıdır.

## 1. Önceki deneyler (tekrar edilmez)

| Kimlik | Ne | Durum | Sonuç (validation) |
|---|---|---|---|
| G08 E00–E06 | TF-IDF kelime/karakter + LR / dengeli LR / MNB | Tamamlandı | En iyi dengeli LR kelime 0,617 |
| G09 / G09.1 | Gelişmiş klasik (SVM vb.), anlamsal gömme + MLP | Tamamlandı | Bkz. [gelismis_modeller.md](gelismis_modeller.md) |
| G092-T01 | BERTurk, ağırlıksız CE (Colab T4) | Tamamlandı | 0,671 |
| **G092-T02** | BERTurk, ağırlıklı CE p = 0,5 (Colab T4) | **Dağıtımda** | 0,6922; özgün test 0,6773 |
| G092-T04 | T02 + sözlüksel füzyon | Tamamlandı | Seçilmedi |
| G21-R43 / R44 | T02 tarifi, tohum 43 / 44 (CPU) | Tamamlandı | 0,6918 / 0,6838 |
| G21-MT | Çok görevli CE3 + 0,5·CE5 (CPU) | Tamamlandı | 0,6950. Ölçüt karşılanmadı; 5 yıldız deneysel özelliği oldu |
| G21-ENS | 3 tohum ortalaması | Tamamlandı | 0,6949. GA sıfırı içeriyor |
| G21-PH | Sonradan sınıf ofseti | Tamamlandı | 0,6938. GA sıfırı içeriyor |
| G32-C07 | Sonradan logit ayarı (τ dev'de) | **Bu turda tamamlandı** | τ ≈ 0; kazanç yok (T02: −0,003) |
| G32-KAL | Kalibrasyon: sıcaklık / vektör / izotonik | **Bu turda tamamlandı** | Bkz. G32 |
| G21-LS / G21-LA | Etiket yumuşatma / logit ayarı | Uygulandı, **koşturulmadı** | Bu kayıt defterinde C08 / C05 |

## 2. Yeni kayıt defteri (uygulandı, GPU'da henüz koşturulmadı)

Öncelik 1 en yüksektir. Durum sütunundaki "planlandı", kodun hazır ve yerel duman testinden geçmiş olduğu, ancak
gerçek eğitimin yapılmadığı anlamına gelir.

| Kimlik | Aile | Açıklama | Öncelik | Neden |
|---|---|---|---:|---|
| A01 | A | T02 tarifi, yeni koşucu (referans) | 1 | Aynı boru hattında adil referans |
| C05 | C | Balanced Softmax (≡ logit-ayarlı τ = 1) | 1 | İlkeli önsel düzeltmesi; T02 ağırlıklarından farklı karar sınırı |
| E01 | E | BERTurk 128k sözlük | 1 | Ucuz, aynı aile; daha az alt sözcük bölünmesi |
| G01 | G | Çok görevli **CORAL** (λ = 0,5) | 1 | G21-MT'den farklı: sıra tutarlı yıldız başlığı |
| B05 | B | Hibrit ılımlı örnekleme α = 0,5, ağırlıksız CE | 2 | 1:1:1 yerine ara dağılım |
| C02 | C | Focal γ = 2 | 2 | Kolay Olumlu örneklerin baskınlığını azaltır |
| C03 | C | Class-Balanced β = 0,9999 | 2 | Etkin örnek sayısına göre yumuşak ağırlık |
| C08 | C | Etiket yumuşatma ε = 0,1 + T02 ağırlıkları | 2 | Gürültü ve aşırı güvene karşı |
| F01 | F | Hiyerarşik: Olumlu / değil → Olumsuz / Nötr | 2 | En büyük hata kütlesi Nötr ↔ Olumlu |
| E02 | E | Türkçe ELECTRA base | 2 | Farklı ön eğitim hedefi; topluluk çeşitliliği |
| B01, B06 | B | WeightedRandomSampler α = 0,5; tam denge α = 0 (keşif) | 3 | B05 ile karşılaştırma |
| C04, C09 | C | CB-Focal; ordinal komşu yumuşatma | 3 | Tamamlayıcı |
| D01 | D | Katman bazlı LR azaltımı 0,9, LR 3e-5 | 3 | Ezberleme açığına karşı |
| F02 | F | Hiyerarşik: Nötr / değil → Olumlu / Olumsuz | 3 | F01 alternatifi |
| I01 | I | OOF şüpheli örnek ağırlığı 0,5 (etiket değişmez) | 3 | CL bulguları |
| B02, B03, B04, B07 | B | Çoğaltma / azaltma / hibrit + hafif ağırlık / dinamik | 4 | Tam örnekleme karşılaştırması |
| C06, C10 | C | Logit ayarı τ = 0,5; Generalized CE | 4 | Tamamlayıcı |
| D02, D04 | D | Kosinüs 4 epok; dropout 0,2 + WD 0,05 | 4 | Düzenlileştirme |
| G02 | G | CORAL λ = 1,0 | 4 | Yardımcı kayıp ağırlığı duyarlılığı |
| I02 | I | Yumuşak hedef 0,8·özgün + 0,2·OOF | 4 | Etiketi koruyan yumuşak hedef |
| D03 | D | max_len 128 | 5 | G32: yalnızca %0,7 kesiliyor |
| E03 | E | XLM-RoBERTa base | 5 | Çok dilli, yavaş; Türkçe özel modeller önce |
| J01–J03 | J | En iyi kodlayıcı + en iyi kayıp / örnekleme / CORAL | sonra | Yalnızca dev'de A01'i +0,005 geçen ailelerden, otomatik |
| H | H | Eşit ve dev-ağırlıklı olasılık ortalaması (≤ 3 üye) | sonra | `result_import.ensembles`; ağırlıklar dev'de seçilir |

**Örnekleme ile ağırlığın birlikte kullanımı:** Kayıt defteri, güçlü örnekleme (α < 0,75) ile sınıf ağırlıklı veya
önsel düzeltmeli kaybın birlikteliğini **reddeder**, çünkü bu aşırı düzeltme yaratır. Bilinçli bir istisna gerekiyorsa
`notes.allow_double_rebalancing` ile açılır.

## 3. Reddedilenler (gerekçeli)

| Kimlik | Ne | Gerekçe |
|---|---|---|
| H-STACK | Transformer OOF yığınlama | K kat ek eğitim (≈5× GPU) ister; ücretsiz bütçeyi aşar. Dev ağırlıklı ortalama kullanılır |
| E-COSMOS | ytu-ce-cosmos Türkçe BERT | Lisans ve sürüm doğrulanmadı |
| SYNTH | Sentetik / LLM yorum ve etiket | Veri kısıtı |
| EXT-DATA | TRSAv1 vb. dış veri | Veri kısıtı |
| RELABEL | Model tahminine göre etiket değiştirme / silme | Bilimsel bütünlük |
| Duygu-ince-ayarlı dış ağırlıklar | Ör. TRSAv1 üzerinde ayarlanmış HF modelleri | Birincil aday yapılmaz (dolaylı dış denetim) |

## 4. Profiller

Tahminler T4 içindir ve **ölçülmemiştir**. Gerçek değer defterdeki hız ölçümüyle (Bölüm 6–7) güncellenir.

| Profil | Deneyler | Tahmini T4 süresi |
|---|---|---|
| SMOKE_TEST (varsayılan) | A01, F01, G01 · %2 alt küme, 1 epok | ≈5–10 dk |
| QUICK_PILOT | A01, C05, B05, C02, C03, C08, F01, G01, E01, E02, B06, C09 · %35, 2 epok | ≈1,5–2 sa |
| PRIORITY_EXPERIMENTS | A01, C05, E01, G01, B05, C02, C03, C08, F01, E02 · tam veri, 3 epok | ≈2,5–4 sa |
| FULL_TRAINING | J01–J03 (otomatik) | ≈0,5–1 sa |
| CONFIRMATION | En iyi dev adayı + A01 × tohum 43, 44 | ≈1–1,5 sa |

**Tahminin dayanağı:**

- BERT-base, fp16, parti 32, ortalama ≈ 20–40 belirteç: T4'te yaklaşık 0,06–0,10 sn/adım beklenir.
- Tam epok 2.093 adımdır; buna değerlendirme süresi eklenir.
- Bu bir varsayımdır. Defter ilk çalıştırmada gerçek hızı ölçer.
