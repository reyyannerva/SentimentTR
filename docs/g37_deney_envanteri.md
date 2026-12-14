# G37 — Deney envanteri, hipotezler ve öncelik tablosu

Bu belge `scripts/build_notebook_06.py` ile aynı kaynaktan, **`sentimenttr.lab.registry`** kayıt defterinden üretilmiştir (kod ile belge arasında kimlik kayması olmasın diye). Hiçbir deney bu çalışmada GPU'da koşturulmamıştır; durum sütunu olmayan tüm satırlar **UYGULANDI — ÇALIŞTIRILMADI** durumundadır.

## 1. Önceki deneyler (tekrar edilmez)

| Kimlik | Ne | Sonuç | G37'deki karşılığı |
|---|---|---|---|
| G092-T01 | BERTurk ağırlıksız CE | validation Macro-F1 0,671 | C01 kontrollü tekrarı |
| G092-T02 | BERTurk ağırlıklı CE p=0,5 (dağıtımda) | val 0,6922 · test 0,6773 | A00 = aynı tarif |
| G092-T04 | T02 + sözlüksel füzyon | seçilmedi | J ailesinde klasik füzyon farklı (TF-IDF LR) |
| G21-R43/R44 | T02 tarifi tohum 43/44 (CPU) | 0,6918 / 0,6838; ort. 0,6893 ± 0,0047 | tekrar edilmez |
| G21-MT | CE3 + 0,5·CE5 | 0,6950; QWK 0,775 | tekrar edilmez; G01–G06 farklı ordinal kayıplar |
| G21-ENS | 3 tohum ortalaması | 0,6949 (GA 0'ı içeriyor) | J ailesinde çeşitli kodlayıcılar |
| G21-PH / G32-C07 | Sonradan ofset / logit ayarı | kazanç yok | K ailesinde yeni adaylara ayrı varyant |
| G32-KAL | Sıcaklık / vektör / izotonik | yalnız sıcaklık önerildi | tüm adaylara sıcaklık |
| G34 (A01–J03) | 05 defteri kayıt defteri | UYGULANDI-ÇALIŞTIRILMADI | 06 defteri yerine geçer |

Diğer önceki bulgular: T02 öğrenme eğrisinde en iyi dev Macro-F1 son adımda (6276/6279); validation'da ≥0,95 güvenli 231 hatanın 156'sı Nötr; G30: 987 yıldız-çelişkili grup (8.616 kayıt) ve 310 duygu-çelişkili grup (4.524 kayıt) tüm bölümlerde. G37 yerel ölçümü (yalnız fit): 626 / 5.390 ve 204 / 2.850.

## 2. Bilimsel hipotez tablosu

| Kod | Eksen | Hipotez | Dayanak |
|---|---|---|---|
| H1 | Ön işleme | T02 *cased* BERTurk'e küçük harfli metin veriyor; özgün harf düzeni (P01) ön eğitim dağılımına uyar ve bilgi kazandırabilir. Klasik agresif temizlik (P02) ünlem/emoji/olumsuzlama ipuçlarını sileceği için zarar beklenir. | Ön eğitim–ince ayar dağılım uyumu; Türkçe büyük harf/özel ad bilgisi |
| H2 | Dengeleme | Ilımlı eğitim örneklemesi (70/15/15–60/20/20) Nötr duyarlılığını artırır; tam denge Olumlu kesinliğini ve doğruluğu bozar. Ertelenmiş örnekleme temsil öğrenimini korur. | Cao vd. 2019 (DRW/DRS); Teke vd. 2025 (alt örnekleme doğruluğu düşürdü) |
| H3 | Kayıp / dengesizlik | Önsel düzeltmeli kayıplar (Balanced Softmax, LDAM-DRW) sınıf ağırlığından farklı bir karar sınırı öğrenir; azınlık marjını büyütür. | Ren vd. 2020; Menon vd. 2021; Cao vd. 2019 |
| H4 | Gürültü / kayıp | Gürültüye dayanıklı kayıplar (SCE, yumuşatma) çelişkili yıldız etiketlerinin ezberlenmesini azaltır (izleme–dev açığı ≈0,15). | Wang vd. 2019; Zhang & Sabuncu 2018; Müller vd. 2019 |
| H5 | Kodlayıcı | Daha yeni/büyük ön eğitimli Türkçe kodlayıcı (TabiBERT) veya farklı ön eğitim hedefi (ELECTRA) temsil sınırını yükseltir ve topluluk çeşitliliği sağlar. | TabiBERT (arXiv 2512.23065): TabiBench'te BERTurk +1,62 |
| H6 | İnce ayar | T02'nin dev F1'i son adımda hâlâ en iyiydi; daha uzun/kosinüs eğitim, EMA veya LLRD kazanç verebilir. Ezberleme açığı düzenlileştirme ister. | Mosbach vd. 2021; Sun vd. 2019 |
| H7 | Hiyerarşi | Nötr ↔ Olumlu karışıklığı baskın; ayrı karar aşamaları Nötr sınırını netleştirebilir (yumuşak birleşim hata yayılımını sınırlar). | Hiyerarşik sınıflandırma; Nötr'ün ara sınıf olması |
| H8 | Ordinal | 1–5★ sıralı denetim (CORN, dağılım öğrenmesi) 3★ sınırını komşu yıldızlarla birlikte öğretir; G21-MT'deki CE5'ten farklı olarak sıra tutarlıdır. | Shi vd. 2023; Gao vd. 2017; G21-MT QWK 0,775 |
| H9 | Karşıtsal | Grup-farkında SupCon sınıf içi sıkılık/sınıflar arası ayrım sağlar; aynı metnin farklı etiketli kopyalarını negatif yapmamak gürültü zararını sınırlar. | Khosla vd. 2020; Gunel vd. 2021 |
| H10 | Gürültü / veri merkezli | Aynı metnin ampirik etiket dağılımı (yumuşak hedef) çelişkili grupların zararını azaltır; veri haritasının sınıf içi 'zor' bölgesinin hafif ağırlıklandırılması Nötr'ü bastırmadan gürültüyü azaltır. | Swayamdipta vd. 2020; Northcutt vd. 2021 |
| H11 | Topluluk / karar | Farklı kodlayıcı ve başlıklardan gelen tamamlayıcı hatalar topluluk kazancı yaratır; ordinal Bayes kuralı Olumsuz↔Olumlu atlamalarını azaltır. | G21-ENS (aynı tarif, düşük çeşitlilik → kazanç yok) |

## 3. Yeni deneyler ve öncelik tablosu

Öncelik 1 en yüksek. QUICK_RESEARCH öncelik ≤2, STANDARD_RESEARCH ≤3, EXTENDED_RESEARCH tümünü pilotlar. Her satır A00'dan yalnızca `A00 farkı` sütunundaki alanlarla ayrılır (tek faktör).

| Deney | Aile | Öncelik | Hipotez | Açıklama | A00 farkı |
|---|---|---|---|---|---|
| A00 | A | 1 | Referans | Kontrollü referans: T02 tarifi (BERTurk cased, ağırlıklı CE p=0,5, 72 token, 3 epok) | — |
| P01 | P | 1 | H1 | Girdi: özgün harf düzeni (cased_masked) | text_view=cased_masked |
| P02 | P | 3 | H1 | Girdi: klasik agresif temizlik (noktalama/emoji/rakam yok) | text_view=classic_aggressive |
| P03 | P | 3 | H1 | Girdi: cased + karakter tekrarı normalizasyonu | text_view=normalized_repeats |
| B01 | B | 2 | H2 | Hibrit örnekleme 70/15/15 (≈ karekök) | balance_method=hybrid, balance_target=[0.15, 0.15, 0.7], class_weighting=none |
| B02 | B | 2 | H2 | Hibrit örnekleme 60/20/20 | balance_method=hybrid, balance_target=[0.2, 0.2, 0.6], class_weighting=none |
| B03 | B | 3 | H2 | Hibrit örnekleme 50/25/25 | balance_method=hybrid, balance_target=[0.25, 0.25, 0.5], class_weighting=none |
| B04 | B | 4 | H2 | Hibrit tam denge (keşif) | balance_method=hybrid, balance_target=[1, 1, 1], class_weighting=none |
| B05 | B | 2 | H2 | Sınıf-farkında parti 60/20/20 | balance_method=class_aware, balance_target=[0.2, 0.2, 0.6], class_weighting=none |
| B06 | B | 3 | H2 | Ertelenmiş örnekleme (DRS): 1. epok özgün, sonra 60/20/20 | balance_method=hybrid, balance_target=[0.2, 0.2, 0.6], balance_defer_epochs=1, class_weighting=none |
| B07 | B | 4 | H2 | Dönen alt örnekleme 60/20/20 (her epok farklı çoğunluk alt kümesi) | balance_method=undersample, balance_target=[0.2, 0.2, 0.6], class_weighting=none |
| B08 | B | 4 | H2 | Azınlık çoğaltma 70/15/15 | balance_method=oversample, balance_target=[0.15, 0.15, 0.7], class_weighting=none |
| B09 | B | 4 | H2 | WeightedRandomSampler 70/15/15 | balance_method=weighted_random, balance_target=[0.15, 0.15, 0.7], class_weighting=none |
| C01 | C | 3 | H3 | Ağırlıksız CE (T01 tarifi; ağırlığın etkisi) | class_weighting=none |
| C02 | C | 1 | H3 | Balanced Softmax (önsel düzeltmeli, ağırlıksız) | loss=balanced_softmax, class_weighting=none |
| C03 | C | 1 | H3 | LDAM-DRW (kosinüs başlık, s=30, m_max=0,5; ağırlık %67 adımdan sonra) | loss=ldam, head=cosine, class_weighting=effective_number, drw_start=0.67 |
| C04 | C | 2 | H3 | Focal γ=1 + T02 ağırlıkları | loss=focal, focal_gamma=1.0 |
| C05 | C | 3 | H3 | Class-Balanced CE β=0,9999 | class_weighting=effective_number |
| C06 | C | 2 | H4 | Etiket yumuşatma ε=0,1 + T02 ağırlıkları | loss=label_smoothing |
| C07 | C | 3 | H4 | Ordinal komşu yumuşatma ε=0,1 + T02 ağırlıkları | loss=ordinal_smoothing |
| C08 | C | 2 | H4 | Symmetric CE (α=1, β=0,5) + T02 ağırlıkları | loss=sce |
| C09 | C | 4 | H4 | Generalized CE q=0,7 + T02 ağırlıkları | loss=gce |
| C10 | C | 3 | H3 | Ertelenmiş yeniden ağırlıklandırma (DRW): CE, ağırlıklar %67 adımdan sonra | drw_start=0.67 |
| D01 | D | 2 | H5 | BERTurk 128k cased | model_id=dbmdz/bert-base-turkish-128k-cased, model_revision=None |
| D02 | D | 2 | H5 | Türkçe ELECTRA base (LR 5e-5) | model_id=dbmdz/electra-base-turkish-cased-discriminator, model_revision=None, learning_rate=5e-05, pooling=cls |
| D03 | D | 1 | H5 | TabiBERT (ModernBERT, Apache-2.0; LR 3e-5) | model_id=boun-tabilab/TabiBERT, model_revision=None, learning_rate=3e-05, pooling=cls |
| D04 | D | 3 | H5 | YTÜ Cosmos BERT base uncased | model_id=ytu-ce-cosmos/turkish-base-bert-uncased, model_revision=None |
| D05 | D | 5 | H5 | XLM-RoBERTa base (çok dilli) | model_id=FacebookAI/xlm-roberta-base, model_revision=None, pooling=cls |
| E01 | E | 2 | H6 | Katman bazlı LR azaltımı 0,9 + LR 3e-5 | layer_decay=0.9, learning_rate=3e-05 |
| E02 | E | 2 | H6 | EMA (0,999) ağırlıklarla değerlendirme | ema_decay=0.999 |
| E03 | E | 3 | H6 | Çoklu örnek dropout ×5 (başlık dropout 0,3) | msd_samples=5, head_dropout=0.3 |
| E04 | E | 3 | H6 | R-Drop α=1 (≈2× hesap) | rdrop_alpha=1.0 |
| E05 | E | 3 | H6 | Dizi uzunluğu 128 (kesilme %0,7 → %0) | max_len=128 |
| E06 | E | 3 | H6 | LP-FT: ilk 300 adım yalnız başlık eğitilir | head_warmup_steps=300 |
| E07 | E | 2 | H6 | 4 epok eşdeğeri + kosinüs (T02 dev F1 son adımda hâlâ en iyiydi) | epochs=4.0, scheduler=cosine |
| E08 | E | 4 | H6 | Dropout 0,2 + ağırlık azaltımı 0,05 | dropout=0.2, weight_decay=0.05 |
| F01 | F | 2 | H7 | Hiyerarşik yumuşak: Olumlu/değil → Olumsuz/Nötr (ağırlıksız ikili kayıplar) | head=hierarchical |
| F02 | F | 3 | H7 | Hiyerarşik yumuşak: Nötr/değil → Olumlu/Olumsuz (Nötr uzmanı; ağırlıksız) | head=hierarchical, hierarchy=neu_first |
| F03 | F | 3 | H7 | Bire-karşı-hepsi uzmanlar (ortak kodlayıcı, 3 ikili başlık; ağırlıksız) | head=ovr |
| G01 | G | 1 | H8 | Çok görevli CORN yıldız (λ=0,5) | star_head=corn |
| G02 | G | 2 | H8 | Çok görevli yıldız dağılımı öğrenmesi (Gauss σ=0,75) | star_head=ldl |
| G03 | G | 2 | H8 | Çok görevli CE5 + duygu–yıldız tutarlılığı (0,2) + belirsizlik ağırlığı | star_head=ce5, consistency_weight=0.2, task_weighting=uncertainty |
| G04 | G | 2 | H8 | Yalnız 5 yıldız (CE5) → 3 sınıf olasılık birleşimi | head=stars_only, star_head=ce5 |
| G05 | G | 3 | H8 | Çok görevli CORAL (λ=0,5) | star_head=coral |
| G06 | G | 3 | H8 | Yalnız CORN yıldız → 3 sınıf birleşimi | head=stars_only, star_head=corn |
| H01 | H | 2 | H9 | CE(ağırlıklı) + 0,1·SupCon (τ=0,1, grup-farkında) | supcon_weight=0.1, proj_dim=128 |
| H02 | H | 2 | H9 | SupCon + sınıf-farkında parti 60/20/20 (ağırlıksız CE) | supcon_weight=0.1, proj_dim=128, balance_method=class_aware, balance_target=[0.2, 0.2, 0.6], class_weighting=none |
| H03 | H | 3 | H9 | SupCon sıralı farkında (Olumsuz↔Olumlu negatif ağırlığı 2) | supcon_weight=0.1, proj_dim=128, supcon_far_weight=2.0 |
| H04 | H | 4 | H9 | İki aşamalı: 1. epok yalnız SupCon, sonra CE + SupCon | supcon_weight=0.1, proj_dim=128, supcon_only_epochs=1.0 |
| I01 | I | 1 | H10 | Ampirik grup yumuşak hedefi (λ=1; yalnız fit gruplarından) | noise_mode=soft_group, loss=soft_target |
| I02 | I | 3 | H10 | OOF şüpheli örnek ağırlığı 0,5 (sınıf içi) | noise_mode=oof_downweight |
| I03 | I | 4 | H10 | OOF yumuşak hedef 0,8·özgün + 0,2·OOF | noise_mode=oof_soft, noise_lambda=0.2, loss=soft_target |
| I04 | I | 2 | H10 | Veri haritası: A00'ın 'zor' bölgesi ağırlık 0,5 (sınıf içi yüzdelik) | noise_mode=cartography_downweight |
| I05 | I | 3 | H10 | Müfredat: OOF zorluğuna göre sınıf içi sıralı ağırlık 0,3→1 (ilk 1,5 epok) | noise_mode=curriculum, noise_weight=0.3 |

Önceliğe göre sayı: {1: 7, 2: 18, 3: 20, 4: 8, 5: 1} (toplam 54; A00 dahil).

Aile anahtarı: A referans · P ön işleme · B dengeleme · C kayıp · D kodlayıcı · E ince ayar · F hiyerarşik · G sıralı/çok görevli · H SupCon · I gürültü/veri merkezli. Topluluklar (J) ve karar kuralları (K) eğitim gerektirmez; defterin 33–34. bölümlerinde yalnız dev'de uydurularak üretilir. Birleşimler (L01…) tam eğitim sonuçlarından otomatik kurulur.

## 4. Bilinçli olarak reddedilen yaklaşımlar

| Kimlik | Ne | Gerekçe |
|---|---|---|
| R-COTEACH | Co-teaching | İki eşzamanlı kodlayıcı (≈2× GPU/bellek); veri haritası ve OOF ağırlığı daha ucuz sinyal verir. |
| R-OHEM | Kayba göre zor örnek madenciliği | Yıldız kaynaklı gürültüde en yüksek kayıplı örnekler büyük ölçüde çelişkili/yanlış etiketlidir (veri haritası 'zor' bölgesi); gürültüyü büyütür. Focal (C04) yumuşak sürümüdür. |
| R-STACK-OOF | Transformer OOF yığınlama | K kat ek eğitim (≈5× GPU). Dev'de üst-öğrenici (J) sınırlı alternatiftir. |
| R-LORA | LoRA / PEFT | Amaç bellek tasarrufu değil en yüksek başarım; 110–150M kodlayıcı T4'te tam ince ayara sığıyor. Literatürde LoRA'nın tam ince ayarı aşması beklenmez. |
| R-SWA | SWA | EMA (E02) aynı ağırlık ortalaması fikrini tek koşuda sağlar; SWA ek LR çizelgesi ve BN gerektirmez ama 3 epokluk ince ayarda örnek az. |
| R-LARGE | Büyük kodlayıcılar (XLM-R large vb.) | T4 belleği ve 4–6 saat bütçe; düşük öncelikli XLM-R base bile 2,5× parametre. |
| R-SENTFT | Duyguya ince ayarlı dış modeller | Eğitim verisi ve örtüşme belirsiz (ör. TRSAv1); dolaylı dış denetim — veri kısıtı. |
| R-DATA | Dış veri, sentetik yorum, geri çeviri, LLM etiketi, yeniden etiketleme, kayıt silme | Veri kısıtı; bilimsel bütünlük. |
| R-OPTUNA | Sınırsız Optuna araması | Validation çoklu karşılaştırma riski; yerine dev'de küçük, önceden tanımlı ızgara (Bölüm 27). |

## 5. 05 defterine göre farklar

- 05 (G34) bir aday listesiydi ve **hiç çalıştırılmadı**; 06 onun yerine geçer.
- 06'da yeni: metin görünümü ablasyonu (P), açık hedef dağılımlı ve sınıf-farkında örnekleme (B), LDAM-DRW / SCE / GCE (C), TabiBERT ve Cosmos (D), LLRD/EMA/MSD/R-Drop/LP-FT/uzun eğitim (E), OvR ve Nötr-önce hiyerarşi (F), CORN/LDL/tutarlılık/belirsizlik ağırlığı/yalnız-yıldız (G), grup-farkında SupCon (H), grup yumuşak hedef / OOF / veri haritası / müfredat (I).
- Aşamalı planlayıcı (pilot → tam → birleşim → tohum), bit düzeyinde devam, imza denetimi, canlı ilerleme, GPU ölçümüyle bütçe.
- 05 paketinde `research/losses.py::_up` sonsuz özyineleme hatası vardı (fp16/bf16'da her kayıp çağrısı çökerdi); G37'de düzeltildi. **Eski G35 paketi düzeltmeyi içermez** (bkz. doğrulama raporu).

