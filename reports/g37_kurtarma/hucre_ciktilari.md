# G37 defter çıktıları (kurtarılmış)

Kaynak SHA-256: `50dc48e7e758b217c7727b929ffebc4a251a2ac757daf12018f0ac048ec08054`


## [0] 06 — SentimentTR İleri NLP Araştırma Defteri (Google Colab GPU)


## [1] 1. Araştırma problemi


## [2] 2. Önceki çalışmaların özeti


## [3] 3. Literatür bulguları


## [4] 4. Araştırma hipotezleri


### Hücre 5 (exec 36)
```text
[TABLO] tablolar/h05_t1.csv  (11 satır)
    kod                    eksen  \
0    H1                Ön işleme   
1    H2                Dengeleme   
2    H3      Kayıp / dengesizlik   
3    H4          Gürültü / kayıp   
4    H5                Kodlayıcı   
5    H6                İnce ayar   
6    H7                Hiyerarşi   
7    H8                  Ordinal   
8    H9                Karşıtsal   
9   H10  Gürültü / veri merkezli   
10  H11         Topluluk / karar   

                                              hipotez  \
0   T02 *cased* BERTurk'e küçük harfli metin veriy...   
1   Ilımlı eğitim örneklemesi (70/15/15–60/20/20) ...   
2   Önsel düzeltmeli kayıplar (Balanced Softmax, L...   
3   Gürültüye dayanıklı kayıplar (SCE, yumuşatma) ...   
4   Daha yeni/büyük ön eğitimli Türkçe kodlayıcı (...   
5   T02'nin dev F1'i son adımda hâlâ en iyiydi; da...   
6   Nötr ↔ Olumlu karışıklığı baskın; ayrı karar a...   
7   1–5★ sıralı denetim (CORN, dağılım öğrenmesi) ...   
8   Grup-farkında SupCon sınıf içi sıkılık/sınıfla...   
9   Aynı metnin ampirik etiket dağılımı (yumuşak h...   
10  Farklı kodlayıcı ve başlıklardan gelen tamamla...   

                                              dayanak  
0   Ön eğitim–ince ayar dağılım uyumu; Türkçe büyü...  
1   Cao vd. 2019 (DRW/DRS); Teke vd. 2025 (alt örn...  
2          Ren vd. 2020; Menon vd. 2021; Cao vd. 2019  
3   Wang vd. 2019; Zhang & Sabuncu 2018; Müller vd...  
4   TabiBERT (arXiv 2512.23065): TabiBench'te BERT...  
5                      Mosbach vd. 2021; Sun vd. 2019  
6   Hiyerarşik sınıflandırma; Nötr'ün ara sınıf ol...  
7        Shi vd. 2023; Gao vd. 2017; G21-MT QWK 0,775  
8                     Khosla vd. 2020; Gunel vd. 2021  
9            Swayamdipta vd. 2020; Northcutt vd. 2021  
10  G21-ENS (aynı tarif, düşük çeşitlilik → kazanç...
```


## [6] 5. Veri kısıtları, gizlilik ve etik kurallar


## [7] 6. Değerlendirme protokolü


## [8] 7. Colab ortamı ve GPU denetimi


### Hücre 9 (exec 37)
```text
Python 3.13.18 | torch 2.14.1+cu130 | Colab: True | yerel test: False
GPU: Tesla T4 | bellek 15.6 GB | hesaplama yeteneği 7.5 | BF16: var
name, memory.used [MiB], memory.total [MiB], driver_version
Tesla T4, 649 MiB, 15360 MiB, 580.82.07

Boş disk (/): 247.0 GB
```


## [10] 8. Merkezi yapılandırma ve çalışma profilleri


### Hücre 11 (exec 38)
```text
Profil: EXTENDED_RESEARCH | bütçe: 720 dk | çıktı: /content/g37_sonuclar
```


## [12] 9. Eğitim paketinin yüklenmesi ve SHA-256 doğrulaması


### Hücre 13 (exec 39)
```text
✔ ZIP SHA-256 doğrulandı: b7ac7aa2cd2dd7e10201e665a5c355e540370be6e9e9eabf95932d65ecd17b6b
✔ Paket doğrulandı: {'fit': 66968, 'dev': 7441, 'val': 15949} | veri parmak izi 75bc592847c3
Bölüm çakışmaları: {'train_validation_groups': 0, 'fit_dev_groups': 0, 'train_validation_texts': 0}
```


## [14] 10. Google Drive kalıcılığı (isteğe bağlı, kullanıcı onayıyla)


### Hücre 15 (exec 40)
```text
Drive kapalı. Sonuçlar /content/g37_sonuclar altında; çalışma zamanı silinirse kaybolur → Bölüm 39'da ZIP'i indirin.
Bu klasörde önceden tamamlanmış/başarısız 10 koşu var: ['A00-SMOKE', 'B05-SMOKE', 'C03-SMOKE', 'E02-SMOKE', 'F01-SMOKE', 'G01-SMOKE', 'G04-SMOKE', 'H01-SMOKE', 'I01-SMOKE', 'P01-SMOKE']
```


## [16] 11. GPU hız ölçümü ve bütçe tahmini


### Hücre 17 (exec 41)
```text
Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

Ölçüm: {'gpu': 'Tesla T4', 'duyarlik': 'fp16', 'sn_adim': 0.1121, 'tepe_bellek_gb': 2.52, 'degerlendirme_metin_sn': 958}

[TABLO] tablolar/h17_t1.csv  (7 satır)
              profil                                           açıklama pilot  \
0         SMOKE_TEST  Boru hattı denetimi: her kod yolu (başlıklar, ...    10   
1     QUICK_RESEARCH  Öncelik 1–2 adaylarının pilotu (24 aday + A00)...    25   
2  STANDARD_RESEARCH  Öncelik 1–3 pilotu (44 aday + A00), en iyi 6 +...    45   
3  EXTENDED_RESEARCH  Tüm adayların pilotu (53 aday + A00), en iyi 1...    54   
4  FULL_CONFIRMATION  Yalnız doğrulama: dev'de en iyi aday ve A00 iç...     0   
5             CUSTOM  Kullanıcının seçtiği deney kimlikleri ve aşama...     —   
6             RESUME  Son profili, uyumlu kontrol noktaları ve tamam...     —   

  tam_eğitim tohum    tahmini_dk disk_gb  
0          0     0         10–20     1.5  
1          4     0       164–246       4  
2          9     0       321–482       7  
3         14     4       481–722      12  
4          0     6        79–119       4  
5          —     —  seçime bağlı       —  
6          —     —  seçime bağlı       —  
Tam eğitim (3 epok = 6279 adım) tahmini: 11.7 dk + değerlendirme
```


## [18] 12. Veri setine genel bakış ve sınıf dağılımı


### Hücre 19 (exec 42)
```text
[TABLO] tablolar/h19_t1.csv  (3 satır)
           fit   dev    val
Olumsuz   3718   413    887
Nötr      3249   361    774
Olumlu   60001  6667  14288
[TABLO] tablolar/h19_t2.csv  (5 satır)
      fit   dev    val
1★   2483   275    582
2★   1235   138    305
3★   3249   361    774
4★   7786   870   1805
5★  52215  5797  12483
Dengesizlik (fit): {'counts': [3718, 3249, 60001], 'share': [0.0555, 0.0485, 0.896], 'imbalance_ratio_max_min': np.float64(18.47), 'effective_classes_entropy': 1.5}

[GRAFİK] grafikler/h19_g1.png
[GRAFİK] grafikler/h19_g2.png
Ürün özeti (fit+dev, anonim anahtar): {'available': True, 'products': 731, 'reviews_per_product_median': 58.0, 'reviews_per_product_p90': 243.0, 'reviews_per_product_max': 874, 'top10_product_share': 0.0875, 'products_with_any_neutral': 511, 'neutral_share_by_product_p90': 0.1089}
```


## [20] 13. Metin uzunluğu ve token analizi


### Hücre 21 (exec 43)
```text
clean_lower  medyan 12 | p95 42 | p99 69 | maks 99 | >72: %0.66 | >128: %0.000
cased_masked medyan 12 | p95 43 | p99 70 | maks 151 | >72: %0.74 | >128: %0.006

[TABLO] tablolar/h21_t1.csv  (3 satır)
     sinif  kayit  kelime_medyan  kelime_p90  karakter_medyan  \
0  Olumsuz   3718           10.0        28.0             64.0   
1     Nötr   3249            8.0        23.0             49.0   
2   Olumlu  60001            7.0        21.0             47.0   

   karakter_ortalama  token_medyan  token_p95  token_p99  token_max  \
0               85.9          15.0       53.0       73.0         99   
1               70.5          12.0       44.0       70.0         98   
2               67.7          11.0       41.0       68.0         99   

   kesilme_72  kesilme_128  
0      0.0108          0.0  
1      0.0071          0.0  
2      0.0063          0.0  
[GRAFİK] grafikler/h21_g1.png
```


## [22] 14. Tekrar eden ve çelişkili metinler


### Hücre 23 (exec 44)
```text
fit {"records": 66968, "groups": 60106, "multi_record_groups": 1719, "records_in_multi_record_groups": 8581, "unique_text_share": 0.8975, "star_conflict_groups": 626, "star_conflict_records": 5390, "sentiment_conflict_groups": 204, "sentiment_conflict_records": 2850, "sentiment_conflict_rate_by_class": {"Olumsuz": 0.0178, "Nötr": 0.08, "Olumlu": 0.0421}, "mean_entropy_bits_by_class": {"Olumsuz": 0.0148, "Nötr": 0.0565, "Olumlu": 0.0151}, "largest_group": 252, "conflict_types": {"Nötr–Olumlu": 150, "Olumsuz–Olumlu": 26, "Olumsuz–Nötr–Olumlu": 15, "Olumsuz–Nötr": 13}}
val {"records": 15949, "groups": 14294, "multi_record_groups": 410, "records_in_multi_record_groups": 2065, "unique_text_share": 0.8962, "star_conflict_groups": 149, "star_conflict_records": 1302, "sentiment_conflict_groups": 47, "sentiment_conflict_records": 686, "sentiment_conflict_rate_by_class": {"Olumsuz": 0.0248, "Nötr": 0.1072, "Olumlu": 0.0407}, "mean_entropy_bits_by_class": {"Olumsuz": 0.0283, "Nötr": 0.1054, "Olumlu": 0.0153}, "largest_group": 121, "conflict_types": {"Nötr–Olumlu": 33, "Olumsuz–Olumlu": 6, "Olumsuz–Nötr–Olumlu": 5, "Olumsuz–Nötr": 3}}

[TABLO] tablolar/h23_t1.csv  (10 satır)
                  group    n  entropy_bits  star_conflict  sentiment_conflict  \
29934  803885128dfa2860  252      0.341154           True                True   
20514  57fbf5e64b9c3f9f  200      0.141441           True                True   
22388  5fd5ed3ddf6e45c7  180      0.183122           True                True   
50368  d6a1797b7df4df2c  131     -0.000000           True               False   
56785  f1cd0656ba60502f  107      0.272336           True                True   
14498  3e4d6f96a277328e   99      0.162775           True                True   
58461  f8c9418d842f4be2   98      0.371232           True                True   
49229  d1be0036bb5edfc6   94     -0.000000           True               False   
51579  dbad2d289b14e9f6   72      0.105591           True                True   
49151  d160638c93387c05   65      0.114676           True                True   

       s1  s2  s3  s4   s5  c0  c1   c2  
29934   0   0  16  61  175   0  16  236  
20514   0   0   4  37  159   0   4  196  
22388   0   0   5  14  161   0   5  175  
50368   0   0   0   9  122   0   0  131  
56785   0   0   5  30   72   0   5  102  
14498   1   0   1   5   92   1   1   97  
58461   0   0   7  19   72   0   7   91  
49229   0   0   0  14   80   0   0   94  
51579   0   0   1   4   67   0   1   71  
49151   0   0   1  17   47   0   1   64  
[GRAFİK] grafikler/h23_g1.png
```


## [24] 15. Nötr sınıfın dilsel örüntüleri


### Hücre 25 (exec 45)
```text
[TABLO] tablolar/h25_t1.csv  (15 satır)
                     oruntu  kayit     pay  Olumsuz_pay      Olumsuz_ga95  \
0               kararsizlik   1328  0.0198       0.0247  (0.0202, 0.0302)   
1            zitlik_baglaci   9100  0.1359       0.2292  (0.2159, 0.2429)   
2             olumsuz_ipucu   4255  0.0635       0.2980  (0.2835, 0.3129)   
3               olumsuzlama   8804  0.1315       0.4131   (0.3974, 0.429)   
4    beklenti_karsilastirma   1899  0.0284       0.0161  (0.0126, 0.0207)   
5             karisik_kutup   1769  0.0264       0.0239  (0.0195, 0.0294)   
6       turkce_karakter_yok   2739  0.0409       0.0385  (0.0327, 0.0451)   
7              urun_ozellik  30992  0.4628       0.4903  (0.4743, 0.5064)   
8         cok_kisa_3_kelime  12689  0.1895       0.1391  (0.1283, 0.1505)   
9   iki_yonlu_degerlendirme   4018  0.0600       0.0672  (0.0596, 0.0757)   
10             kargo_hizmet   7918  0.1182       0.1103  (0.1006, 0.1207)   
11             olumlu_ipucu  37773  0.5640       0.1054   (0.096, 0.1157)   
12                   uzatma   1563  0.0233       0.0132    (0.01, 0.0174)   
13                    emoji   5491  0.0820       0.0307  (0.0256, 0.0367)   
14            ironi_isareti      7  0.0001       0.0000      (0.0, 0.001)   

    Nötr_pay         Nötr_ga95  Olumlu_pay       Olumlu_ga95  notr_lift  
0     0.1003  (0.0905, 0.1111)      0.0152  (0.0142, 0.0162)      5.060  
1     0.3540  (0.3377, 0.3706)      0.1183  (0.1157, 0.1209)      2.605  
2     0.1360  (0.1247, 0.1483)      0.0451  (0.0435, 0.0468)      2.141  
3     0.2659   (0.251, 0.2814)      0.1067  (0.1043, 0.1092)      2.023  
4     0.0437  (0.0372, 0.0513)      0.0283   (0.027, 0.0296)      1.541  
5     0.0379   (0.0318, 0.045)      0.0259  (0.0247, 0.0273)      1.433  
6     0.0456  (0.0389, 0.0533)      0.0408  (0.0392, 0.0424)      1.114  
7     0.4712  (0.4541, 0.4884)      0.4606  (0.4566, 0.4646)      1.018  
8     0.1733  (0.1607, 0.1867)      0.1935  (0.1903, 0.1967)      0.915  
9     0.0511   (0.044, 0.0592)      0.0600   (0.0582, 0.062)      0.852  
10    0.0862   (0.077, 0.0963)      0.1205  (0.1179, 0.1231)      0.729  
11    0.2992  (0.2837, 0.3151)      0.6068  (0.6029, 0.6107)      0.530  
12    0.0086   (0.006, 0.0124)      0.0248   (0.0236, 0.026)      0.369  
13    0.0246  (0.0198, 0.0305)      0.0883   (0.086, 0.0906)      0.300  
14    0.0000     (0.0, 0.0012)      0.0001  (0.0001, 0.0002)      0.000  
[GRAFİK] grafikler/h25_g1.png
```


## [26] 16. Etiket gürültüsü analizi (sınıf-dışı OOF ve güvenli öğrenme)


### Hücre 27 (exec 46)
```text
Sınıf eşikleri t_c: [0.6494, 0.4181, 0.817]
Ortak sayım matrisi (satır: verilen etiket, sütun: tahmini gerçek):

[TABLO] tablolar/h27_t1.csv  (3 satır)
         Olumsuz  Nötr  Olumlu
Olumsuz     2201   717      73
Nötr         434  1522     349
Olumlu       527  5437   40917
İşaretlenen oran (sınıf bazında): {'Olumsuz': 0.2125, 'Nötr': 0.241, 'Olumlu': 0.0994} | toplam işaretli: 7537
OOF klasik model fit Macro-F1: 0.6217
```


## [28] 17. Yıldız–metin uyumsuzluğu ve indirgenemez hata tabanı


### Hücre 29 (exec 47)
```text
fit {'unavoidable_errors': 295, 'share': 0.00441, 'oracle_recall_upper_bound': {'Olumsuz': 0.9919, 'Nötr': 0.9391, 'Olumlu': 0.9989}, 'note': 'Grup çoğunluk kâhini; eşitlikte ilk sınıf. Gerçek modeller bu sınırın altında kalır.'}
val {'unavoidable_errors': 101, 'share': 0.00633, 'oracle_recall_upper_bound': {'Olumsuz': 0.9853, 'Nötr': 0.9109, 'Olumlu': 0.9987}, 'note': 'Grup çoğunluk kâhini; eşitlikte ilk sınıf. Gerçek modeller bu sınırın altında kalır.'}
Uyumsuzluk göstergeleri (fit): {'olumlu_ipucu_ama_1_2_yildiz': 164, 'olumsuz_ipucu_ama_4_5_yildiz': 1148, 'olumlu_ipucu_3_yildiz': 638, 'kayit': 66968, 'not': 'Sözlük tabanlı yaklaşık tespit; insan doğrulaması değildir.'}
Yumuşak hedefi değişen fit kaydı (I01): 2850
```


## [30] 18. Ön işleme görünümleri ve ablasyon tasarımı


### Hücre 31 (exec 48)
```text
[TABLO] tablolar/h31_t1.csv  (4 satır)
                    changed_share  mean_chars  empty_records
clean_lower              0.000000      68.821            0.0
cased_masked             0.566868      68.821            0.0
classic_aggressive       0.397847      67.510           54.0
normalized_repeats       0.582442      68.746            0.0
turkish_lower(cased) == clean_lower oranı: 1.0000
```


## [32] 19. Dengeleme stratejileri (yalnızca eğitim)


### Hücre 33 (exec 49)
```text
[TABLO] tablolar/h33_t1.csv  (6 satır)
              aday  Olumsuz   Nötr  Olumlu  hibrit_Nötr_tekrar_ort  \
0            özgün    0.056  0.049   0.896                    1.00   
1         70/15/15    0.150  0.150   0.700                    3.09   
2         60/20/20    0.200  0.200   0.600                    4.12   
3         50/25/25    0.250  0.250   0.500                    5.15   
4             eşit    0.333  0.333   0.333                    6.87   
5  karekök (α=0,5)    0.168  0.157   0.675                    3.24   

   hibrit_Olumlu_görülen_pay  altörnekleme_epok_boyu  
0                      1.000                   66968  
1                      0.781                   21660  
2                      0.670                   16245  
3                      0.558                   12996  
4                      0.372                    9747  
5                      0.753                   20687  
[GRAFİK] grafikler/h33_g1.png
[TABLO] tablolar/h33_t2.csv  (6 satır)
            yöntem                    hedef                    etkin  \
0           hybrid          [0.2, 0.2, 0.6]          [0.2, 0.2, 0.6]   
1      undersample          [0.2, 0.2, 0.6]          [0.2, 0.2, 0.6]   
2       oversample          [0.2, 0.2, 0.6]          [0.2, 0.2, 0.6]   
3  weighted_random          [0.2, 0.2, 0.6]  [0.2004, 0.2016, 0.598]   
4      class_aware          [0.2, 0.2, 0.6]  [0.1875, 0.1875, 0.625]   
5           hybrid  [0.168, 0.1571, 0.6749]  [0.168, 0.1571, 0.6749]   

   epok_kaydı  benzersiz_pay  Nötr_maks_tekrar parti_başı_min  
0       66969         0.7040                13      [0, 1, 8]  
1       16245         0.2426                 1     [1, 1, 11]  
2      100001         1.0000                17      [0, 0, 0]  
3       66968         0.5368                13      [0, 0, 6]  
4       66976         0.7291                 4     [6, 6, 20]  
5       66968         0.7790                10     [0, 0, 12]
```


## [34] 20. Kayıp fonksiyonları: formüller, kaynaklar ve gradyan denetimi


### Hücre 35 (exec 50)
```text
[TABLO] tablolar/h35_t1.csv  (9 satır)
              kayıp    değer göreli_gradyan_hatası
0                ce   1.9796               4.3e-09
1             focal   1.6133               4.9e-05
2  balanced_softmax   2.2920               1.9e-06
3    logit_adjusted   2.2920               1.9e-06
4              ldam  12.7192               1.8e-08
5   label_smoothing   1.9944               2.1e-08
6               gce   0.8605               1.4e-08
7               sce   3.3509               1.8e-08
8       soft_target   1.9490               1.9e-08
LDAM marjları (Olumsuz, Nötr, Olumlu): [0.483 0.5   0.241] | log-önsel: [-2.891 -3.026 -0.11 ]

[GRAFİK] grafikler/h35_g1.png
```


## [36] 21. Kodlayıcı seçenekleri


### Hücre 37 (exec 51)
```text
[TABLO] tablolar/h37_t1.csv  (6 satır)
                           aday  \
0       BERTurk 32k cased (T02)   
1            BERTurk 128k cased   
2           Türkçe ELECTRA base   
3         TabiBERT (ModernBERT)   
4  YTÜ Cosmos BERT base uncased   
5              XLM-RoBERTa base   

                                               hf  param_m  sözlük  \
0                   dbmdz/bert-base-turkish-cased      110   32000   
1              dbmdz/bert-base-turkish-128k-cased      184  128000   
2  dbmdz/electra-base-turkish-cased-discriminator      110   32000   
3                           boun-tabilab/TabiBERT      149   50176   
4         ytu-ce-cosmos/turkish-base-bert-uncased      110   32000   
5                     FacebookAI/xlm-roberta-base      278  250002   

              lisans                                          ön_eğitim  \
0                MIT          35 GB Türkçe (OSCAR, Wikipedia, OPUS vb.)   
1                MIT                     aynı korpus, daha büyük sözlük   
2                MIT     ELECTRA ayırt edici (replaced token detection)   
3         Apache-2.0  1T token, 86,6 milyar tokenlık çok alanlı Türk...   
4  MIT (model kartı)             taranmış Türkçe veri (Kesgin vd. 2023)   
5                MIT                                    CC-100, 100 dil   

                                                 not  
0                              Referans; sürüm sabit  
1  Daha az alt sözcük bölünmesi; gömme katmanı büyük  
2     Farklı ön eğitim hedefi → topluluk çeşitliliği  
3                   transformers ≥ 4.48; RoPE, GeGLU  
4         Uncased: clean_lower girdisiyle doğal uyum  
5             Çok dilli; yavaş, büyük; düşük öncelik  
[TABLO] tablolar/h37_t2.csv  (5 satır)
  deney                                           model       lr havuzlama  \
0   D01              dbmdz/bert-base-turkish-128k-cased  0.00002    pooler   
1   D02  dbmdz/electra-base-turkish-cased-discriminator  0.00005       cls   
2   D03                           boun-tabilab/TabiBERT  0.00003       cls   
3   D04         ytu-ce-cosmos/turkish-base-bert-uncased  0.00002    pooler   
4   D05                     FacebookAI/xlm-roberta-base  0.00002       cls   

   öncelik                                    açıklama  
0        2                          BERTurk 128k cased  
1        2               Türkçe ELECTRA base (LR 5e-5)  
2        1  TabiBERT (ModernBERT, Apache-2.0; LR 3e-5)  
3        3                YTÜ Cosmos BERT base uncased  
4        5                XLM-RoBERTa base (çok dilli)
```


## [38] 22. İnce ayar stratejileri


### Hücre 39 (exec 52)
```text
[TABLO] tablolar/h39_t1.csv  (8 satır)
  deney  öncelik                                           açıklama  \
0   E01        2             Katman bazlı LR azaltımı 0,9 + LR 3e-5   
1   E02        2             EMA (0,999) ağırlıklarla değerlendirme   
2   E03        3        Çoklu örnek dropout ×5 (başlık dropout 0,3)   
3   E04        3                             R-Drop α=1 (≈2× hesap)   
4   E05        3              Dizi uzunluğu 128 (kesilme %0,7 → %0)   
5   E06        3         LP-FT: ilk 300 adım yalnız başlık eğitilir   
6   E07        2  4 epok eşdeğeri + kosinüs (T02 dev F1 son adım...   
7   E08        4                Dropout 0,2 + ağırlık azaltımı 0,05   

                              fark (A00'a göre)  
0  {'layer_decay': 0.9, 'learning_rate': 3e-05}  
1                          {'ema_decay': 0.999}  
2       {'msd_samples': 5, 'head_dropout': 0.3}  
3                          {'rdrop_alpha': 1.0}  
4                              {'max_len': 128}  
5                    {'head_warmup_steps': 300}  
6        {'epochs': 4.0, 'scheduler': 'cosine'}  
7        {'dropout': 0.2, 'weight_decay': 0.05}
```


## [40] 23. Hiyerarşik sınıflandırma


### Hücre 41 (exec 53)
```text
pos_first [1. 1. 1. 1.]
neu_first [1. 1. 1. 1.]
OvR: [1. 1. 1. 1.]
```


## [42] 24. Sıralı ve çok görevli öğrenme


### Hücre 43 (exec 54)
```text
CORN satır toplamları: [1. 1. 1. 1. 1.]
5→3 bileşim: [0.7551 0.0669 0.1781]
LDL hedefi (3★): [0.015 0.219 0.532 0.219 0.015]
```


## [44] 25. Denetimli karşıtsal öğrenme (SupCon)


### Hücre 45 (exec 55)
```text
ayrı gruplar: 3.7156 | 0 ve 1 aynı metin: 5.1115
```


## [46] 26. Gürültüye dayanıklı eğitim ve veri haritası


### Hücre 47 (exec 56)
```text
[TABLO] tablolar/h47_t1.csv  (5 satır)
  deney                     mod  \
0   I01              soft_group   
1   I02          oof_downweight   
2   I03                oof_soft   
3   I04  cartography_downweight   
4   I05              curriculum   

                                            açıklama  
0  Ampirik grup yumuşak hedefi (λ=1; yalnız fit g...  
1         OOF şüpheli örnek ağırlığı 0,5 (sınıf içi)  
2              OOF yumuşak hedef 0,8·özgün + 0,2·OOF  
3  Veri haritası: A00'ın 'zor' bölgesi ağırlık 0,...  
4  Müfredat: OOF zorluğuna göre sınıf içi sıralı ...
```


## [48] 27. Deney kayıt defteri, öncelik tablosu ve reddedilen yaklaşımlar


### Hücre 49 (exec 57)
```text
[TABLO] tablolar/h49_t1.csv  (54 satır)
   deney aile  öncelik   hipotez  \
0    A00    A        1  Referans   
1    P01    P        1        H1   
2    P02    P        3        H1   
3    P03    P        3        H1   
4    B01    B        2        H2   
5    B02    B        2        H2   
6    B03    B        3        H2   
7    B04    B        4        H2   
8    B05    B        2        H2   
9    B06    B        3        H2   
10   B07    B        4        H2   
11   B08    B        4        H2   
12   B09    B        4        H2   
13   C01    C        3        H3   
14   C02    C        1        H3   
15   C03    C        1        H3   
16   C04    C        2        H3   
17   C05    C        3        H3   
18   C06    C        2        H4   
19   C07    C        3        H4   
20   C08    C        2        H4   
21   C09    C        4        H4   
22   C10    C        3        H3   
23   D01    D        2        H5   
24   D02    D        2        H5   
25   D03    D        1        H5   
26   D04    D        3        H5   
27   D05    D        5        H5   
28   E01    E        2        H6   
29   E02    E        2        H6   
30   E03    E        3        H6   
31   E04    E        3        H6   
32   E05    E        3        H6   
33   E06    E        3        H6   
34   E07    E        2        H6   
35   E08    E        4        H6   
36   F01    F        2        H7   
37   F02    F        3        H7   
38   F03    F        3        H7   
39   G01    G        1        H8   
40   G02    G        2        H8   
41   G03    G        2        H8   
42   G04    G        2        H8   
43   G05    G        3        H8   
44   G06    G        3        H8   
45   H01    H        2        H9   
46   H02    H        2        H9   
47   H03    H        3        H9   
48   H04    H        4        H9   
49   I01    I        1       H10   
50   I02    I        3       H10   
51   I03    I        4       H10   
52   I04    I        2       H10   
53   I05    I        3       H10   

                                             açıklama  \
0   Kontrollü referans: T02 tarifi (BERTurk cased,...   
1             Girdi: özgün harf düzeni (cased_masked)   
2   Girdi: klasik agresif temizlik (noktalama/emoj...   
3      Girdi: cased + karakter tekrarı normalizasyonu   
4               Hibrit örnekleme 70/15/15 (≈ karekök)   
5                           Hibrit örnekleme 60/20/20   
6                           Hibrit örnekleme 50/25/25   
7                            Hibrit tam denge (keşif)   
8                       Sınıf-farkında parti 60/20/20   
9   Ertelenmiş örnekleme (DRS): 1. epok özgün, son...   
10  Dönen alt örnekleme 60/20/20 (her epok farklı ...   
11                          Azınlık çoğaltma 70/15/15   
12                     WeightedRandomSampler 70/15/15   
13       Ağırlıksız CE (T01 tarifi; ağırlığın etkisi)   
14    Balanced Softmax (önsel düzeltmeli, ağırlıksız)   
15  LDAM-DRW (kosinüs başlık, s=30, m_max=0,5; ağı...   
16                        Focal γ=1 + T02 ağırlıkları   
17                         Class-Balanced CE β=0,9999   
18           Etiket yumuşatma ε=0,1 + T02 ağırlıkları   
19    Ordinal komşu yumuşatma ε=0,1 + T02 ağırlıkları   
20        Symmetric CE (α=1, β=0,5) + T02 ağırlıkları   
21             Generalized CE q=0,7 + T02 ağırlıkları   
22  Ertelenmiş yeniden ağırlıklandırma (DRW): CE, ...   
23                                 BERTurk 128k cased   
24                      Türkçe ELECTRA base (LR 5e-5)   
25         TabiBERT (ModernBERT, Apache-2.0; LR 3e-5)   
26                       YTÜ Cosmos BERT base uncased   
27                       XLM-RoBERTa base (çok dilli)   
28             Katman bazlı LR azaltımı 0,9 + LR 3e-5   
29             EMA (0,999) ağırlıklarla değerlendirme   
30        Çoklu örnek dropout ×5 (başlık dropout 0,3)   
31                             R-Drop α=1 (≈2× hesap)   
32              Dizi uzunluğu 128 (kesilme %0,7 → %0)   
33         LP-FT: ilk 300 adım yalnız başlık eğitilir   
34  4 epok eşdeğeri + ko
Önceden denenenler:

[TABLO] tablolar/h49_t2.csv  (9 satır)
                 id                                    what  \
0          G092-T01                   BERTurk ağırlıksız CE   
1          G092-T02  BERTurk ağırlıklı CE p=0,5 (dağıtımda)   
2          G092-T04                  T02 + sözlüksel füzyon   
3       G21-R43/R44            T02 tarifi tohum 43/44 (CPU)   
4            G21-MT                           CE3 + 0,5·CE5   
5           G21-ENS                      3 tohum ortalaması   
6  G21-PH / G32-C07            Sonradan ofset / logit ayarı   
7           G32-KAL            Sıcaklık / vektör / izotonik   
8     G34 (A01–J03)                05 defteri kayıt defteri   

                                  result  \
0              validation Macro-F1 0,671   
1               val 0,6922 · test 0,6773   
2                              seçilmedi   
3  0,6918 / 0,6838; ort. 0,6893 ± 0,0047   
4                      0,6950; QWK 0,775   
5               0,6949 (GA 0'ı içeriyor)   
6                             kazanç yok   
7               yalnız sıcaklık önerildi   
8               UYGULANDI-ÇALIŞTIRILMADI   

                                               g37  
0                            C01 kontrollü tekrarı  
1                                 A00 = aynı tarif  
2     J ailesinde klasik füzyon farklı (TF-IDF LR)  
3                                   tekrar edilmez  
4  tekrar edilmez; G01–G06 farklı ordinal kayıplar  
5                 J ailesinde çeşitli kodlayıcılar  
6           K ailesinde yeni adaylara ayrı varyant  
7                            tüm adaylara sıcaklık  
8                          06 defteri yerine geçer  
Bilinçli olarak reddedilenler:

[TABLO] tablolar/h49_t3.csv  (9 satır)
            id                                               what  \
0    R-COTEACH                                        Co-teaching   
1       R-OHEM                   Kayba göre zor örnek madenciliği   
2  R-STACK-OOF                          Transformer OOF yığınlama   
3       R-LORA                                        LoRA / PEFT   
4        R-SWA                                                SWA   
5      R-LARGE               Büyük kodlayıcılar (XLM-R large vb.)   
6     R-SENTFT                   Duyguya ince ayarlı dış modeller   
7       R-DATA  Dış veri, sentetik yorum, geri çeviri, LLM eti...   
8     R-OPTUNA                            Sınırsız Optuna araması   

                                              reason  
0  İki eşzamanlı kodlayıcı (≈2× GPU/bellek); veri...  
1  Yıldız kaynaklı gürültüde en yüksek kayıplı ör...  
2  K kat ek eğitim (≈5× GPU). Dev'de üst-öğrenici...  
3  Amaç bellek tasarrufu değil en yüksek başarım;...  
4  EMA (E02) aynı ağırlık ortalaması fikrini tek ...  
5  T4 belleği ve 4–6 saat bütçe; düşük öncelikli ...  
6  Eğitim verisi ve örtüşme belirsiz (ör. TRSAv1)...  
7                    Veri kısıtı; bilimsel bütünlük.  
8  Validation çoklu karşılaştırma riski; yerine d...  
EXTENDED_RESEARCH: şu anki plan 54 koşu (sonraki aşamalar pilot sonuçlarına göre eklenir): ['A00-P', 'P01-P', 'P02-P', 'P03-P', 'B01-P', 'B02-P', 'B03-P', 'B04-P', 'B05-P', 'B06-P', 'B07-P', 'B08-P', 'B09-P', 'C01-P', 'C02-P', 'C03-P', 'C04-P', 'C05-P', 'C06-P', 'C07-P', 'C08-P', 'C09-P', 'C10-P', 'D01-P', 'D02-P', 'D03-P', 'D04-P', 'D05-P', 'E01-P', 'E02-P', 'E03-P', 'E04-P', 'E05-P', 'E06-P', 'E07-P', 'E08-P', 'F01-P', 'F02-P', 'F03-P', 'G01-P', 'G02-P', 'G03-P', 'G04-P', 'G05-P', 'G06-P', 'H01-P', 'H02-P', 'H03-P', 'H04-P', 'I01-P', 'I02-P', 'I03-P', 'I04-P', 'I05-P']
```


## [50] 28. Eğitimin çalıştırılması (canlı ilerleme)


### Hücre 51 (exec 58)
```text
[TABLO] tablolar/h51_t1.csv  (1 satır)
<IPython.core.display.HTML object>
11:00:39 ▶ A00-P [pilot] Kontrollü referans: T02 tarifi (BERTurk cased, ağırlıklı CE p=0,5, 72 token, 3 epok)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:01:16 A00-P | adım 366/1466 | dev Macro-F1 0.6529 (Nötr 0.347) | izleme 0.6633 ★
11:01:51 A00-P | adım 732/1466 | dev Macro-F1 0.6638 (Nötr 0.342) | izleme 0.6999 ★
11:02:27 A00-P | adım 1098/1466 | dev Macro-F1 0.6689 (Nötr 0.380) | izleme 0.7333 ★
11:03:02 A00-P | adım 1464/1466 | dev Macro-F1 0.6896 (Nötr 0.399) | izleme 0.7587 ★
11:03:05 A00-P | adım 1466/1466 | dev Macro-F1 0.6894 (Nötr 0.399) | izleme 0.7587
11:03:12 ✔ A00-P: dev 0.6896 | val Macro-F1 0.6755 | Nötr F1 0.369 | Olumsuz F1 0.697 | 2.4 dk
11:03:13 ▶ P01-P [pilot] Girdi: özgün harf düzeni (cased_masked)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:03:49 P01-P | adım 366/1466 | dev Macro-F1 0.6343 (Nötr 0.261) | izleme 0.6698 ★
11:04:25 P01-P | adım 732/1466 | dev Macro-F1 0.6739 (Nötr 0.361) | izleme 0.6808 ★
11:05:00 P01-P | adım 1098/1466 | dev Macro-F1 0.6853 (Nötr 0.381) | izleme 0.7323 ★
11:05:35 P01-P | adım 1464/1466 | dev Macro-F1 0.6807 (Nötr 0.367) | izleme 0.7410
11:05:37 P01-P | adım 1466/1466 | dev Macro-F1 0.6809 (Nötr 0.367) | izleme 0.7410
11:05:37 P01-P: erken durdurma (sabır 2).
11:05:45 ✔ P01-P: dev 0.6853 | val Macro-F1 0.6780 | Nötr F1 0.378 | Olumsuz F1 0.693 | 2.4 dk
11:05:45 ▶ P02-P [pilot] Girdi: klasik agresif temizlik (noktalama/emoji/rakam yok)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:06:21 P02-P | adım 366/1466 | dev Macro-F1 0.6629 (Nötr 0.333) | izleme 0.6537 ★
11:06:56 P02-P | adım 732/1466 | dev Macro-F1 0.6594 (Nötr 0.338) | izleme 0.6784
11:07:31 P02-P | adım 1098/1466 | dev Macro-F1 0.6739 (Nötr 0.370) | izleme 0.7312 ★
11:08:05 P02-P | adım 1464/1466 | dev Macro-F1 0.6731 (Nötr 0.360) | izleme 0.7377
11:08:07 P02-P | adım 1466/1466 | dev Macro-F1 0.6731 (Nötr 0.360) | izleme 0.7377
11:08:07 P02-P: erken durdurma (sabır 2).
11:08:14 ✔ P02-P: dev 0.6739 | val Macro-F1 0.6719 | Nötr F1 0.367 | Olumsuz F1 0.691 | 2.3 dk
11:08:15 ▶ P03-P [pilot] Girdi: cased + karakter tekrarı normalizasyonu

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:08:51 P03-P | adım 366/1466 | dev Macro-F1 0.6419 (Nötr 0.290) | izleme 0.6264 ★
11:09:27 P03-P | adım 732/1466 | dev Macro-F1 0.6724 (Nötr 0.356) | izleme 0.6997 ★
11:10:02 P03-P | adım 1098/1466 | dev Macro-F1 0.6810 (Nötr 0.381) | izleme 0.7512 ★
11:10:37 P03-P | adım 1464/1466 | dev Macro-F1 0.6795 (Nötr 0.356) | izleme 0.7644
11:10:40 P03-P | adım 1466/1466 | dev Macro-F1 0.6795 (Nötr 0.356) | izleme 0.7644
11:10:40 P03-P: erken durdurma (sabır 2).
11:10:47 ✔ P03-P: dev 0.6810 | val Macro-F1 0.6739 | Nötr F1 0.374 | Olumsuz F1 0.686 | 2.4 dk
11:10:48 ▶ B01-P [pilot] Hibrit örnekleme 70/15/15 (≈ karekök)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:11:25 B01-P | adım 366/1466 | dev Macro-F1 0.6531 (Nötr 0.331) | izleme 0.6971 ★
11:11:59 B01-P | adım 732/1466 | dev Macro-F1 0.6817 (Nötr 0.385) | izleme 0.7531 ★
11:12:35 B01-P | adım 1098/1466 | dev Macro-F1 0.6821 (Nötr 0.373) | izleme 0.7991 ★
11:13:10 B01-P | adım 1464/1466 | dev Macro-F1 0.6797 (Nötr 0.375) | izleme 0.8139
11:13:12 B01-P | adım 1466/1466 | dev Macro-F1 0.6797 (Nötr 0.375) | izleme 0.8139
11:13:12 B01-P: erken durdurma (sabır 2).
11:13:20 ✔ B01-P: dev 0.6821 | val Macro-F1 0.6699 | Nötr F1 0.346 | Olumsuz F1 0.701 | 2.4 dk
11:13:20 ▶ B02-P [pilot] Hibrit örnekleme 60/20/20

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:13:57 B02-P | adım 366/1466 | dev Macro-F1 0.6635 (Nötr 0.351) | izleme 0.6937 ★
11:14:32 B02-P | adım 732/1466 | dev Macro-F1 0.6762 (Nötr 0.378) | izleme 0.7597 ★
11:15:07 B02-P | adım 1098/1466 | dev Macro-F1 0.6739 (Nötr 0.376) | izleme 0.8025
11:15:42 B02-P | adım 1464/1466 | dev Macro-F1 0.6846 (Nötr 0.377) | izleme 0.8107 ★
11:15:45 B02-P | adım 1466/1466 | dev Macro-F1 0.6846 (Nötr 0.377) | izleme 0.8107
11:15:52 ✔ B02-P: dev 0.6846 | val Macro-F1 0.6739 | Nötr F1 0.369 | Olumsuz F1 0.696 | 2.4 dk
11:15:53 ▶ B03-P [pilot] Hibrit örnekleme 50/25/25

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:16:30 B03-P | adım 366/1466 | dev Macro-F1 0.6623 (Nötr 0.344) | izleme 0.7013 ★
11:17:05 B03-P | adım 732/1466 | dev Macro-F1 0.6688 (Nötr 0.341) | izleme 0.7483 ★
11:17:40 B03-P | adım 1098/1466 | dev Macro-F1 0.6630 (Nötr 0.339) | izleme 0.7839
11:18:15 B03-P | adım 1464/1466 | dev Macro-F1 0.6670 (Nötr 0.343) | izleme 0.8110
11:18:15 B03-P: erken durdurma (sabır 2).
11:18:23 ✔ B03-P: dev 0.6688 | val Macro-F1 0.6513 | Nötr F1 0.317 | Olumsuz F1 0.686 | 2.3 dk
11:18:23 ▶ B04-P [pilot] Hibrit tam denge (keşif)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

11:19:01 B04-P | adım 366/1466 | dev Macro-F1 0.6407 (Nötr 0.322) | izleme 0.6927 ★
11:19:35 B04-P | adım 732/1466 | dev Macro-F1 0.6315 (Nötr 0.288) | izleme 0.7280
11:20:11 B04-P | adım 1098/1466 | dev Macro-F1 0.6555 (Nötr 0.324) | izleme 0.7923 ★
11:20:46 B04-P | adım 1464/1466 | dev Macro-F1 0.6440 (Nötr 0.302) | izleme 0.7749
11:20:49 B04-P | adım 1466/1466 | dev Macro-F1 0.6440 (Nötr 0.302) | izleme 0.7749
11:20:49 B04-P: erken durdurma (sabır 2).
11:20:56 ✔ B04-P: dev 0.6555 | val Macro-F1 0.6570 | Nötr F1 0.335 | Olumsuz F1 0.690 | 2.4 dk
11:20:57 ▶ B05-P [pilot] Sınıf-farkında parti 60/20/20

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:21:47 B05-P | adım 366/1466 | dev Macro-F1 0.6707 (Nötr 0.352) | izleme 0.7135 ★
11:22:36 B05-P | adım 732/1466 | dev Macro-F1 0.6774 (Nötr 0.371) | izleme 0.7879 ★
11:23:25 B05-P | adım 1098/1466 | dev Macro-F1 0.6857 (Nötr 0.395) | izleme 0.8351 ★
11:24:13 B05-P | adım 1464/1466 | dev Macro-F1 0.6799 (Nötr 0.375) | izleme 0.8504
11:24:16 B05-P | adım 1466/1466 | dev Macro-F1 0.6799 (Nötr 0.375) | izleme 0.8504
11:24:16 B05-P: erken durdurma (sabır 2).
11:24:24 ✔ B05-P: dev 0.6857 | val Macro-F1 0.6733 | Nötr F1 0.367 | Olumsuz F1 0.695 | 3.3 dk
11:24:24 ▶ B06-P [pilot] Ertelenmiş örnekleme (DRS): 1. epok özgün, sonra 60/20/20

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:25:01 B06-P | adım 366/1466 | dev Macro-F1 0.5419 (Nötr 0.037) | izleme 0.5553 ★
11:25:36 B06-P | adım 732/1466 | dev Macro-F1 0.6224 (Nötr 0.208) | izleme 0.6597 ★
11:26:11 B06-P | adım 1098/1466 | dev Macro-F1 0.6826 (Nötr 0.397) | izleme 0.7616 ★
11:26:47 B06-P | adım 1464/1466 | dev Macro-F1 0.6854 (Nötr 0.376) | izleme 0.7734 ★
11:26:50 B06-P | adım 1466/1466 | dev Macro-F1 0.6854 (Nötr 0.376) | izleme 0.7734
11:26:57 ✔ B06-P: dev 0.6854 | val Macro-F1 0.6704 | Nötr F1 0.351 | Olumsuz F1 0.702 | 2.4 dk
11:26:57 ▶ B07-P [pilot] Dönen alt örnekleme 60/20/20 (her epok farklı çoğunluk alt kümesi)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:27:34 B07-P | adım 366/1466 | dev Macro-F1 0.6181 (Nötr 0.268) | izleme 0.6285 ★
11:28:10 B07-P | adım 732/1466 | dev Macro-F1 0.6831 (Nötr 0.384) | izleme 0.7731 ★
11:28:44 B07-P | adım 1098/1466 | dev Macro-F1 0.6757 (Nötr 0.368) | izleme 0.8117
11:29:19 B07-P | adım 1464/1466 | dev Macro-F1 0.6801 (Nötr 0.370) | izleme 0.8153
11:29:19 B07-P: erken durdurma (sabır 2).
11:29:27 ✔ B07-P: dev 0.6831 | val Macro-F1 0.6717 | Nötr F1 0.378 | Olumsuz F1 0.676 | 2.3 dk
11:29:27 ▶ B08-P [pilot] Azınlık çoğaltma 70/15/15

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:30:03 B08-P | adım 366/1466 | dev Macro-F1 0.6720 (Nötr 0.367) | izleme 0.7039 ★
11:30:39 B08-P | adım 732/1466 | dev Macro-F1 0.6754 (Nötr 0.358) | izleme 0.7445 ★
11:31:14 B08-P | adım 1098/1466 | dev Macro-F1 0.6704 (Nötr 0.347) | izleme 0.8059
11:31:49 B08-P | adım 1464/1466 | dev Macro-F1 0.6820 (Nötr 0.372) | izleme 0.8206 ★
11:31:52 B08-P | adım 1466/1466 | dev Macro-F1 0.6820 (Nötr 0.372) | izleme 0.8193
11:31:59 ✔ B08-P: dev 0.6820 | val Macro-F1 0.6808 | Nötr F1 0.375 | Olumsuz F1 0.704 | 2.4 dk
11:32:00 ▶ B09-P [pilot] WeightedRandomSampler 70/15/15

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

11:32:36 B09-P | adım 366/1466 | dev Macro-F1 0.6620 (Nötr 0.342) | izleme 0.6372 ★
11:33:11 B09-P | adım 732/1466 | dev Macro-F1 0.6663 (Nötr 0.337) | izleme 0.7222 ★
11:33:46 B09-P | adım 1098/1466 | dev Macro-F1 0.6804 (Nötr 0.378) | izleme 0.7845 ★
11:34:21 B09-P | adım 1464/1466 | dev Macro-F1 0.6824 (Nötr 0.380) | izleme 0.8116 ★
11:34:24 B09-P | adım 1466/1466 | dev Macro-F1 0.6824 (Nötr 0.380) | izleme 0.8116
11:34:32 ✔ B09-P: dev 0.6824 | val Macro-F1 0.6674 | Nötr F1 0.358 | Olumsuz F1 0.685 | 2.4 dk
11:34:32 ▶ C01-P [pilot] Ağırlıksız CE (T01 tarifi; ağırlığın etkisi)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:35:08 C01-P | adım 366/1466 | dev Macro-F1 0.5419 (Nötr 0.037) | izleme 0.5553 ★
11:35:43 C01-P | adım 732/1466 | dev Macro-F1 0.6224 (Nötr 0.208) | izleme 0.6597 ★
11:36:18 C01-P | adım 1098/1466 | dev Macro-F1 0.6333 (Nötr 0.269) | izleme 0.7112 ★
11:36:53 C01-P | adım 1464/1466 | dev Macro-F1 0.6563 (Nötr 0.284) | izleme 0.7505 ★
11:36:56 C01-P | adım 1466/1466 | dev Macro-F1 0.6563 (Nötr 0.284) | izleme 0.7505
11:37:03 ✔ C01-P: dev 0.6563 | val Macro-F1 0.6596 | Nötr F1 0.298 | Olumsuz F1 0.712 | 2.4 dk
11:37:04 ▶ C02-P [pilot] Balanced Softmax (önsel düzeltmeli, ağırlıksız)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

11:37:40 C02-P | adım 366/1466 | dev Macro-F1 0.6578 (Nötr 0.345) | izleme 0.6535 ★
11:38:15 C02-P | adım 732/1466 | dev Macro-F1 0.6603 (Nötr 0.341) | izleme 0.6677 ★
11:38:50 C02-P | adım 1098/1466 | dev Macro-F1 0.6574 (Nötr 0.379) | izleme 0.7092
11:39:25 C02-P | adım 1464/1466 | dev Macro-F1 0.6607 (Nötr 0.336) | izleme 0.7012 ★
11:39:28 C02-P | adım 1466/1466 | dev Macro-F1 0.6615 (Nötr 0.338) | izleme 0.7012 ★
11:39:35 ✔ C02-P: dev 0.6615 | val Macro-F1 0.6573 | Nötr F1 0.335 | Olumsuz F1 0.696 | 2.4 dk
11:39:36 ▶ C03-P [pilot] LDAM-DRW (kosinüs başlık, s=30, m_max=0,5; ağırlık %67 adımdan sonra)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:40:12 C03-P | adım 366/1466 | dev Macro-F1 0.5462 (Nötr 0.000) | izleme 0.5441 ★
11:40:48 C03-P | adım 732/1466 | dev Macro-F1 0.5730 (Nötr 0.038) | izleme 0.6026 ★
11:41:23 C03-P | adım 1098/1466 | dev Macro-F1 0.6722 (Nötr 0.351) | izleme 0.7127 ★
11:41:58 C03-P | adım 1464/1466 | dev Macro-F1 0.6857 (Nötr 0.379) | izleme 0.7245 ★
11:42:01 C03-P | adım 1466/1466 | dev Macro-F1 0.6857 (Nötr 0.379) | izleme 0.7245
11:42:08 ✔ C03-P: dev 0.6857 | val Macro-F1 0.6706 | Nötr F1 0.343 | Olumsuz F1 0.708 | 2.4 dk
11:42:09 ▶ C04-P [pilot] Focal γ=1 + T02 ağırlıkları

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:42:45 C04-P | adım 366/1466 | dev Macro-F1 0.6674 (Nötr 0.370) | izleme 0.6481 ★
11:43:20 C04-P | adım 732/1466 | dev Macro-F1 0.6678 (Nötr 0.351) | izleme 0.6826 ★
11:43:55 C04-P | adım 1098/1466 | dev Macro-F1 0.6634 (Nötr 0.374) | izleme 0.7330
11:44:30 C04-P | adım 1464/1466 | dev Macro-F1 0.6757 (Nötr 0.374) | izleme 0.7462 ★
11:44:33 C04-P | adım 1466/1466 | dev Macro-F1 0.6757 (Nötr 0.374) | izleme 0.7462
11:44:40 ✔ C04-P: dev 0.6757 | val Macro-F1 0.6754 | Nötr F1 0.367 | Olumsuz F1 0.699 | 2.4 dk
11:44:41 ▶ C05-P [pilot] Class-Balanced CE β=0,9999

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:45:17 C05-P | adım 366/1466 | dev Macro-F1 0.6657 (Nötr 0.369) | izleme 0.6676 ★
11:45:52 C05-P | adım 732/1466 | dev Macro-F1 0.6659 (Nötr 0.371) | izleme 0.7040 ★
11:46:27 C05-P | adım 1098/1466 | dev Macro-F1 0.6831 (Nötr 0.403) | izleme 0.7401 ★
11:47:01 C05-P | adım 1464/1466 | dev Macro-F1 0.6763 (Nötr 0.370) | izleme 0.7483
11:47:04 C05-P | adım 1466/1466 | dev Macro-F1 0.6757 (Nötr 0.368) | izleme 0.7483
11:47:04 C05-P: erken durdurma (sabır 2).
11:47:12 ✔ C05-P: dev 0.6831 | val Macro-F1 0.6775 | Nötr F1 0.395 | Olumsuz F1 0.678 | 2.4 dk
11:47:12 ▶ C06-P [pilot] Etiket yumuşatma ε=0,1 + T02 ağırlıkları

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:47:48 C06-P | adım 366/1466 | dev Macro-F1 0.6592 (Nötr 0.360) | izleme 0.6879 ★
11:48:23 C06-P | adım 732/1466 | dev Macro-F1 0.6665 (Nötr 0.353) | izleme 0.6861 ★
11:48:58 C06-P | adım 1098/1466 | dev Macro-F1 0.6774 (Nötr 0.384) | izleme 0.7356 ★
11:49:33 C06-P | adım 1464/1466 | dev Macro-F1 0.6815 (Nötr 0.376) | izleme 0.7551 ★
11:49:36 C06-P | adım 1466/1466 | dev Macro-F1 0.6817 (Nötr 0.377) | izleme 0.7551 ★
11:49:44 ✔ C06-P: dev 0.6817 | val Macro-F1 0.6805 | Nötr F1 0.374 | Olumsuz F1 0.706 | 2.4 dk
11:49:44 ▶ C07-P [pilot] Ordinal komşu yumuşatma ε=0,1 + T02 ağırlıkları

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:50:20 C07-P | adım 366/1466 | dev Macro-F1 0.6626 (Nötr 0.358) | izleme 0.6622 ★
11:50:56 C07-P | adım 732/1466 | dev Macro-F1 0.6782 (Nötr 0.379) | izleme 0.6794 ★
11:51:30 C07-P | adım 1098/1466 | dev Macro-F1 0.6682 (Nötr 0.388) | izleme 0.7293
11:52:05 C07-P | adım 1464/1466 | dev Macro-F1 0.6839 (Nötr 0.383) | izleme 0.7515 ★
11:52:08 C07-P | adım 1466/1466 | dev Macro-F1 0.6839 (Nötr 0.383) | izleme 0.7515
11:52:15 ✔ C07-P: dev 0.6839 | val Macro-F1 0.6773 | Nötr F1 0.379 | Olumsuz F1 0.693 | 2.4 dk
11:52:16 ▶ C08-P [pilot] Symmetric CE (α=1, β=0,5) + T02 ağırlıkları

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:52:52 C08-P | adım 366/1466 | dev Macro-F1 0.6590 (Nötr 0.322) | izleme 0.6624 ★
11:53:27 C08-P | adım 732/1466 | dev Macro-F1 0.6659 (Nötr 0.347) | izleme 0.6978 ★
11:54:02 C08-P | adım 1098/1466 | dev Macro-F1 0.6733 (Nötr 0.379) | izleme 0.7326 ★
11:54:37 C08-P | adım 1464/1466 | dev Macro-F1 0.6867 (Nötr 0.394) | izleme 0.7553 ★
11:54:40 C08-P | adım 1466/1466 | dev Macro-F1 0.6867 (Nötr 0.394) | izleme 0.7553
11:54:47 ✔ C08-P: dev 0.6867 | val Macro-F1 0.6670 | Nötr F1 0.344 | Olumsuz F1 0.695 | 2.4 dk
11:54:48 ▶ C09-P [pilot] Generalized CE q=0,7 + T02 ağırlıkları

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

11:55:24 C09-P | adım 366/1466 | dev Macro-F1 0.6392 (Nötr 0.276) | izleme 0.6138 ★
11:55:59 C09-P | adım 732/1466 | dev Macro-F1 0.6464 (Nötr 0.307) | izleme 0.6366 ★
11:56:34 C09-P | adım 1098/1466 | dev Macro-F1 0.6635 (Nötr 0.378) | izleme 0.7034 ★
11:57:09 C09-P | adım 1464/1466 | dev Macro-F1 0.6751 (Nötr 0.345) | izleme 0.7334 ★
11:57:12 C09-P | adım 1466/1466 | dev Macro-F1 0.6751 (Nötr 0.345) | izleme 0.7334
11:57:19 ✔ C09-P: dev 0.6751 | val Macro-F1 0.6687 | Nötr F1 0.342 | Olumsuz F1 0.698 | 2.4 dk
11:57:20 ▶ C10-P [pilot] Ertelenmiş yeniden ağırlıklandırma (DRW): CE, ağırlıklar %67 adımdan sonra

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

11:57:56 C10-P | adım 366/1466 | dev Macro-F1 0.5419 (Nötr 0.037) | izleme 0.5553 ★
11:58:31 C10-P | adım 732/1466 | dev Macro-F1 0.6224 (Nötr 0.208) | izleme 0.6597 ★
11:59:06 C10-P | adım 1098/1466 | dev Macro-F1 0.6764 (Nötr 0.391) | izleme 0.7284 ★
11:59:40 C10-P | adım 1464/1466 | dev Macro-F1 0.6825 (Nötr 0.379) | izleme 0.7585 ★
11:59:43 C10-P | adım 1466/1466 | dev Macro-F1 0.6825 (Nötr 0.379) | izleme 0.7585
11:59:51 ✔ C10-P: dev 0.6825 | val Macro-F1 0.6779 | Nötr F1 0.363 | Olumsuz F1 0.710 | 2.4 dk
11:59:51 ▶ D01-P [pilot] BERTurk 128k cased

config.json:   0%|          | 0.00/386 [00:00<?, ?B/s]
tokenizer_config.json:   0%|          | 0.00/60.0 [00:00<?, ?B/s]
vocab.txt:   0%|          | 0.00/1.18M [00:00<?, ?B/s]
model.safetensors: reconstructing file:   0%|          |  0.00B /  740MB            
model.safetensors: downloading bytes:           |  0.00B            
Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-128k-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:00:45 D01-P | adım 366/1466 | dev Macro-F1 0.6576 (Nötr 0.317) | izleme 0.6409 ★
12:01:31 D01-P | adım 732/1466 | dev Macro-F1 0.6687 (Nötr 0.347) | izleme 0.7358 ★
12:02:18 D01-P | adım 1098/1466 | dev Macro-F1 0.6917 (Nötr 0.392) | izleme 0.7552 ★
12:03:04 D01-P | adım 1464/1466 | dev Macro-F1 0.6765 (Nötr 0.345) | izleme 0.7464
12:03:07 D01-P | adım 1466/1466 | dev Macro-F1 0.6765 (Nötr 0.345) | izleme 0.7464
12:03:07 D01-P: erken durdurma (sabır 2).
12:03:14 ✔ D01-P: dev 0.6917 | val Macro-F1 0.6805 | Nötr F1 0.381 | Olumsuz F1 0.696 | 3.1 dk
12:03:14 ▶ D02-P [pilot] Türkçe ELECTRA base (LR 5e-5)

config.json:   0%|          | 0.00/1.27k [00:00<?, ?B/s]
tokenizer_config.json:   0%|          | 0.00/83.0 [00:00<?, ?B/s]
vocab.txt:   0%|          | 0.00/251k [00:00<?, ?B/s]
model.safetensors: reconstructing file:   0%|          |  0.00B /  442MB            
model.safetensors: downloading bytes:           |  0.00B            
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
[transformers] ElectraModel LOAD REPORT from: dbmdz/electra-base-turkish-cased-discriminator
Key                                               | Status     |  | 
--------------------------------------------------+------------+--+-
discriminator_predictions.dense_prediction.bias   | UNEXPECTED |  | 
discriminator_predictions.dense_prediction.weight | UNEXPECTED |  | 
discriminator_predictions.dense.bias              | UNEXPECTED |  | 
discriminator_predictions.dense.weight            | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:03:54 D02-P | adım 366/1466 | dev Macro-F1 0.6600 (Nötr 0.321) | izleme 0.6505 ★
12:04:29 D02-P | adım 732/1466 | dev Macro-F1 0.6411 (Nötr 0.316) | izleme 0.6672
12:05:03 D02-P | adım 1098/1466 | dev Macro-F1 0.6848 (Nötr 0.370) | izleme 0.7637 ★
12:05:38 D02-P | adım 1464/1466 | dev Macro-F1 0.6888 (Nötr 0.388) | izleme 0.7906 ★
12:05:41 D02-P | adım 1466/1466 | dev Macro-F1 0.6888 (Nötr 0.388) | izleme 0.7906
12:05:48 ✔ D02-P: dev 0.6888 | val Macro-F1 0.6747 | Nötr F1 0.360 | Olumsuz F1 0.703 | 2.3 dk
12:05:48 ▶ D03-P [pilot] TabiBERT (ModernBERT, Apache-2.0; LR 3e-5)

config.json:   0%|          | 0.00/1.20k [00:00<?, ?B/s]
tokenizer_config.json:   0%|          | 0.00/48.3k [00:00<?, ?B/s]
tokenizer.json:   0%|          | 0.00/2.50M [00:00<?, ?B/s]
special_tokens_map.json:   0%|          | 0.00/970 [00:00<?, ?B/s]
model.safetensors: reconstructing file:   0%|          |  0.00B /  598MB            
model.safetensors: downloading bytes:           |  0.00B            
Loading weights:   0%|          | 0/134 [00:00<?, ?it/s]
[transformers] ModernBertModel LOAD REPORT from: boun-tabilab/TabiBERT
Key               | Status     |  | 
------------------+------------+--+-
head.dense.weight | UNEXPECTED |  | 
decoder.bias      | UNEXPECTED |  | 
head.norm.weight  | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:06:49 D03-P | adım 366/1466 | dev Macro-F1 0.6163 (Nötr 0.207) | izleme 0.5813 ★
12:07:45 D03-P | adım 732/1466 | dev Macro-F1 0.6727 (Nötr 0.368) | izleme 0.6834 ★
12:08:40 D03-P | adım 1098/1466 | dev Macro-F1 0.6818 (Nötr 0.380) | izleme 0.7423 ★
12:09:35 D03-P | adım 1464/1466 | dev Macro-F1 0.6842 (Nötr 0.380) | izleme 0.7782 ★
12:09:41 D03-P | adım 1466/1466 | dev Macro-F1 0.6844 (Nötr 0.381) | izleme 0.7782 ★
12:09:56 ✔ D03-P: dev 0.6844 | val Macro-F1 0.6831 | Nötr F1 0.377 | Olumsuz F1 0.712 | 3.8 dk
12:09:57 ▶ D04-P [pilot] YTÜ Cosmos BERT base uncased

config.json:   0%|          | 0.00/592 [00:00<?, ?B/s]
tokenizer_config.json:   0%|          | 0.00/402 [00:00<?, ?B/s]
vocab.txt:   0%|          | 0.00/263k [00:00<?, ?B/s]
special_tokens_map.json:   0%|          | 0.00/125 [00:00<?, ?B/s]
model.safetensors: reconstructing file:   0%|          |  0.00B /  445MB            
model.safetensors: downloading bytes:           |  0.00B            
Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: ytu-ce-cosmos/turkish-base-bert-uncased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:10:37 D04-P | adım 366/1466 | dev Macro-F1 0.6288 (Nötr 0.227) | izleme 0.6455 ★
12:11:12 D04-P | adım 732/1466 | dev Macro-F1 0.6671 (Nötr 0.313) | izleme 0.6922 ★
12:11:47 D04-P | adım 1098/1466 | dev Macro-F1 0.6733 (Nötr 0.346) | izleme 0.7231 ★
12:12:22 D04-P | adım 1464/1466 | dev Macro-F1 0.6823 (Nötr 0.368) | izleme 0.7238 ★
12:12:25 D04-P | adım 1466/1466 | dev Macro-F1 0.6823 (Nötr 0.368) | izleme 0.7238
12:12:32 ✔ D04-P: dev 0.6823 | val Macro-F1 0.6727 | Nötr F1 0.351 | Olumsuz F1 0.708 | 2.4 dk
12:12:33 ▶ D05-P [pilot] XLM-RoBERTa base (çok dilli)

config.json:   0%|          | 0.00/615 [00:00<?, ?B/s]
tokenizer_config.json:   0%|          | 0.00/25.0 [00:00<?, ?B/s]
sentencepiece.bpe.model:   0%|          | 0.00/5.07M [00:00<?, ?B/s]
tokenizer.json:   0%|          | 0.00/9.10M [00:00<?, ?B/s]
model.safetensors: reconstructing file:   0%|          |  0.00B / 1.12GB            
model.safetensors: downloading bytes:           |  0.00B            
Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] XLMRobertaModel LOAD REPORT from: FacebookAI/xlm-roberta-base
Key                       | Status     |  | 
--------------------------+------------+--+-
lm_head.layer_norm.weight | UNEXPECTED |  | 
lm_head.dense.weight      | UNEXPECTED |  | 
lm_head.dense.bias        | UNEXPECTED |  | 
lm_head.layer_norm.bias   | UNEXPECTED |  | 
lm_head.bias              | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:13:45 D05-P | adım 366/1466 | dev Macro-F1 0.5382 (Nötr 0.052) | izleme 0.5280 ★
12:14:50 D05-P | adım 732/1466 | dev Macro-F1 0.5991 (Nötr 0.251) | izleme 0.6025 ★
12:15:54 D05-P | adım 1098/1466 | dev Macro-F1 0.6529 (Nötr 0.331) | izleme 0.6582 ★
12:16:58 D05-P | adım 1464/1466 | dev Macro-F1 0.6636 (Nötr 0.344) | izleme 0.6590 ★
12:17:01 D05-P | adım 1466/1466 | dev Macro-F1 0.6636 (Nötr 0.344) | izleme 0.6590
12:17:10 ✔ D05-P: dev 0.6636 | val Macro-F1 0.6615 | Nötr F1 0.346 | Olumsuz F1 0.680 | 4.3 dk
12:17:11 ▶ E01-P [pilot] Katman bazlı LR azaltımı 0,9 + LR 3e-5

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:17:47 E01-P | adım 366/1466 | dev Macro-F1 0.6707 (Nötr 0.377) | izleme 0.6548 ★
12:18:22 E01-P | adım 732/1466 | dev Macro-F1 0.6603 (Nötr 0.331) | izleme 0.6739
12:18:57 E01-P | adım 1098/1466 | dev Macro-F1 0.6746 (Nötr 0.394) | izleme 0.7198 ★
12:19:32 E01-P | adım 1464/1466 | dev Macro-F1 0.6806 (Nötr 0.388) | izleme 0.7424 ★
12:19:35 E01-P | adım 1466/1466 | dev Macro-F1 0.6806 (Nötr 0.388) | izleme 0.7417
12:19:42 ✔ E01-P: dev 0.6806 | val Macro-F1 0.6723 | Nötr F1 0.363 | Olumsuz F1 0.693 | 2.4 dk
12:19:42 ▶ E02-P [pilot] EMA (0,999) ağırlıklarla değerlendirme

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:20:22 E02-P | adım 366/1466 | dev Macro-F1 0.3830 (Nötr 0.193) | izleme 0.3782 ★
12:21:01 E02-P | adım 732/1466 | dev Macro-F1 0.5118 (Nötr 0.267) | izleme 0.4903 ★
12:21:40 E02-P | adım 1098/1466 | dev Macro-F1 0.6507 (Nötr 0.350) | izleme 0.6747 ★
12:22:18 E02-P | adım 1464/1466 | dev Macro-F1 0.6720 (Nötr 0.380) | izleme 0.7166 ★
12:22:21 E02-P | adım 1466/1466 | dev Macro-F1 0.6720 (Nötr 0.380) | izleme 0.7166
12:22:28 ✔ E02-P: dev 0.6720 | val Macro-F1 0.6736 | Nötr F1 0.378 | Olumsuz F1 0.680 | 2.6 dk
12:22:29 ▶ E03-P [pilot] Çoklu örnek dropout ×5 (başlık dropout 0,3)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:23:06 E03-P | adım 366/1466 | dev Macro-F1 0.6614 (Nötr 0.375) | izleme 0.6706 ★
12:23:42 E03-P | adım 732/1466 | dev Macro-F1 0.6706 (Nötr 0.360) | izleme 0.6821 ★
12:24:18 E03-P | adım 1098/1466 | dev Macro-F1 0.6730 (Nötr 0.397) | izleme 0.7382 ★
12:24:54 E03-P | adım 1464/1466 | dev Macro-F1 0.6920 (Nötr 0.400) | izleme 0.7524 ★
12:24:57 E03-P | adım 1466/1466 | dev Macro-F1 0.6920 (Nötr 0.400) | izleme 0.7524
12:25:04 ✔ E03-P: dev 0.6920 | val Macro-F1 0.6813 | Nötr F1 0.375 | Olumsuz F1 0.707 | 2.4 dk
12:25:05 ▶ E04-P [pilot] R-Drop α=1 (≈2× hesap)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:25:54 E04-P | adım 366/1466 | dev Macro-F1 0.6698 (Nötr 0.374) | izleme 0.6717 ★
12:26:44 E04-P | adım 732/1466 | dev Macro-F1 0.6782 (Nötr 0.378) | izleme 0.6978 ★
12:27:33 E04-P | adım 1098/1466 | dev Macro-F1 0.6818 (Nötr 0.399) | izleme 0.7401 ★
12:28:22 E04-P | adım 1464/1466 | dev Macro-F1 0.6938 (Nötr 0.393) | izleme 0.7532 ★
12:28:25 E04-P | adım 1466/1466 | dev Macro-F1 0.6938 (Nötr 0.393) | izleme 0.7532
12:28:32 ✔ E04-P: dev 0.6938 | val Macro-F1 0.6788 | Nötr F1 0.373 | Olumsuz F1 0.703 | 3.3 dk
12:28:33 ▶ E05-P [pilot] Dizi uzunluğu 128 (kesilme %0,7 → %0)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:29:09 E05-P | adım 366/1466 | dev Macro-F1 0.6560 (Nötr 0.348) | izleme 0.6650 ★
12:29:44 E05-P | adım 732/1466 | dev Macro-F1 0.6736 (Nötr 0.363) | izleme 0.7024 ★
12:30:20 E05-P | adım 1098/1466 | dev Macro-F1 0.6803 (Nötr 0.401) | izleme 0.7325 ★
12:30:55 E05-P | adım 1464/1466 | dev Macro-F1 0.6881 (Nötr 0.383) | izleme 0.7455 ★
12:30:58 E05-P | adım 1466/1466 | dev Macro-F1 0.6881 (Nötr 0.383) | izleme 0.7455
12:31:05 ✔ E05-P: dev 0.6881 | val Macro-F1 0.6825 | Nötr F1 0.378 | Olumsuz F1 0.708 | 2.4 dk
12:31:06 ▶ E06-P [pilot] LP-FT: ilk 300 adım yalnız başlık eğitilir

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:31:28 E06-P | adım 366/1466 | dev Macro-F1 0.3150 (Nötr 0.000) | izleme 0.3150 ★
12:32:04 E06-P | adım 732/1466 | dev Macro-F1 0.6523 (Nötr 0.317) | izleme 0.6617 ★
12:32:39 E06-P | adım 1098/1466 | dev Macro-F1 0.6743 (Nötr 0.393) | izleme 0.6950 ★
12:33:13 E06-P | adım 1464/1466 | dev Macro-F1 0.6743 (Nötr 0.372) | izleme 0.7102
12:33:16 E06-P | adım 1466/1466 | dev Macro-F1 0.6743 (Nötr 0.372) | izleme 0.7102
12:33:16 E06-P: erken durdurma (sabır 2).
12:33:24 ✔ E06-P: dev 0.6743 | val Macro-F1 0.6725 | Nötr F1 0.396 | Olumsuz F1 0.657 | 2.1 dk
12:33:24 ▶ E07-P [pilot] 4 epok eşdeğeri + kosinüs (T02 dev F1 son adımda hâlâ en iyiydi)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:34:00 E07-P | adım 366/1466 | dev Macro-F1 0.6486 (Nötr 0.372) | izleme 0.6552 ★
12:34:35 E07-P | adım 732/1466 | dev Macro-F1 0.6651 (Nötr 0.364) | izleme 0.7039 ★
12:35:11 E07-P | adım 1098/1466 | dev Macro-F1 0.6657 (Nötr 0.379) | izleme 0.7366 ★
12:35:46 E07-P | adım 1464/1466 | dev Macro-F1 0.6870 (Nötr 0.400) | izleme 0.7453 ★
12:35:48 E07-P | adım 1466/1466 | dev Macro-F1 0.6870 (Nötr 0.400) | izleme 0.7453
12:35:56 ✔ E07-P: dev 0.6870 | val Macro-F1 0.6777 | Nötr F1 0.376 | Olumsuz F1 0.696 | 2.4 dk
12:35:56 ▶ E08-P [pilot] Dropout 0,2 + ağırlık azaltımı 0,05

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:36:32 E08-P | adım 366/1466 | dev Macro-F1 0.6579 (Nötr 0.324) | izleme 0.6312 ★
12:37:07 E08-P | adım 732/1466 | dev Macro-F1 0.6584 (Nötr 0.305) | izleme 0.6281 ★
12:37:43 E08-P | adım 1098/1466 | dev Macro-F1 0.6717 (Nötr 0.383) | izleme 0.6867 ★
12:38:18 E08-P | adım 1464/1466 | dev Macro-F1 0.6857 (Nötr 0.385) | izleme 0.6851 ★
12:38:20 E08-P | adım 1466/1466 | dev Macro-F1 0.6857 (Nötr 0.385) | izleme 0.6851
12:38:28 ✔ E08-P: dev 0.6857 | val Macro-F1 0.6772 | Nötr F1 0.367 | Olumsuz F1 0.703 | 2.4 dk
12:38:28 ▶ F01-P [pilot] Hiyerarşik yumuşak: Olumlu/değil → Olumsuz/Nötr (ağırlıksız ikili kayıplar)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:39:05 F01-P | adım 366/1466 | dev Macro-F1 0.5325 (Nötr 0.000) | izleme 0.5480 ★
12:39:40 F01-P | adım 732/1466 | dev Macro-F1 0.5754 (Nötr 0.074) | izleme 0.6110 ★
12:40:15 F01-P | adım 1098/1466 | dev Macro-F1 0.5738 (Nötr 0.102) | izleme 0.6086
12:40:50 F01-P | adım 1464/1466 | dev Macro-F1 0.6019 (Nötr 0.136) | izleme 0.6588 ★
12:40:52 F01-P | adım 1466/1466 | dev Macro-F1 0.6019 (Nötr 0.136) | izleme 0.6588
12:41:00 ✔ F01-P: dev 0.6019 | val Macro-F1 0.5916 | Nötr F1 0.112 | Olumsuz F1 0.697 | 2.4 dk
12:41:00 ▶ F02-P [pilot] Hiyerarşik yumuşak: Nötr/değil → Olumlu/Olumsuz (Nötr uzmanı; ağırlıksız)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:41:36 F02-P | adım 366/1466 | dev Macro-F1 0.5386 (Nötr 0.000) | izleme 0.5282 ★
12:42:12 F02-P | adım 732/1466 | dev Macro-F1 0.6130 (Nötr 0.175) | izleme 0.6482 ★
12:42:48 F02-P | adım 1098/1466 | dev Macro-F1 0.6337 (Nötr 0.286) | izleme 0.7086 ★
12:43:23 F02-P | adım 1464/1466 | dev Macro-F1 0.6582 (Nötr 0.294) | izleme 0.7601 ★
12:43:25 F02-P | adım 1466/1466 | dev Macro-F1 0.6582 (Nötr 0.294) | izleme 0.7601
12:43:33 ✔ F02-P: dev 0.6582 | val Macro-F1 0.6546 | Nötr F1 0.296 | Olumsuz F1 0.699 | 2.4 dk
12:43:33 ▶ F03-P [pilot] Bire-karşı-hepsi uzmanlar (ortak kodlayıcı, 3 ikili başlık; ağırlıksız)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:44:10 F03-P | adım 366/1466 | dev Macro-F1 0.5503 (Nötr 0.006) | izleme 0.5511 ★
12:44:45 F03-P | adım 732/1466 | dev Macro-F1 0.5690 (Nötr 0.048) | izleme 0.5814 ★
12:45:20 F03-P | adım 1098/1466 | dev Macro-F1 0.6338 (Nötr 0.268) | izleme 0.7155 ★
12:45:55 F03-P | adım 1464/1466 | dev Macro-F1 0.6524 (Nötr 0.282) | izleme 0.7414 ★
12:45:58 F03-P | adım 1466/1466 | dev Macro-F1 0.6524 (Nötr 0.282) | izleme 0.7414
12:46:06 ✔ F03-P: dev 0.6524 | val Macro-F1 0.6545 | Nötr F1 0.292 | Olumsuz F1 0.703 | 2.4 dk
12:46:06 ▶ G01-P [pilot] Çok görevli CORN yıldız (λ=0,5)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:46:44 G01-P | adım 366/1466 | dev Macro-F1 0.6722 (Nötr 0.364) | izleme 0.6496 ★
12:47:20 G01-P | adım 732/1466 | dev Macro-F1 0.6711 (Nötr 0.344) | izleme 0.6747
12:47:56 G01-P | adım 1098/1466 | dev Macro-F1 0.6745 (Nötr 0.387) | izleme 0.7264 ★
12:48:33 G01-P | adım 1464/1466 | dev Macro-F1 0.6928 (Nötr 0.394) | izleme 0.7615 ★
12:48:35 G01-P | adım 1466/1466 | dev Macro-F1 0.6928 (Nötr 0.394) | izleme 0.7615
12:48:43 ✔ G01-P: dev 0.6928 | val Macro-F1 0.6724 | Nötr F1 0.364 | Olumsuz F1 0.694 | 2.5 dk
12:48:44 ▶ G02-P [pilot] Çok görevli yıldız dağılımı öğrenmesi (Gauss σ=0,75)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:49:20 G02-P | adım 366/1466 | dev Macro-F1 0.6621 (Nötr 0.347) | izleme 0.6529 ★
12:49:56 G02-P | adım 732/1466 | dev Macro-F1 0.6712 (Nötr 0.365) | izleme 0.6681 ★
12:50:31 G02-P | adım 1098/1466 | dev Macro-F1 0.6709 (Nötr 0.388) | izleme 0.7255
12:51:06 G02-P | adım 1464/1466 | dev Macro-F1 0.6832 (Nötr 0.383) | izleme 0.7585 ★
12:51:09 G02-P | adım 1466/1466 | dev Macro-F1 0.6832 (Nötr 0.383) | izleme 0.7592
12:51:17 ✔ G02-P: dev 0.6832 | val Macro-F1 0.6733 | Nötr F1 0.353 | Olumsuz F1 0.705 | 2.4 dk
12:51:17 ▶ G03-P [pilot] Çok görevli CE5 + duygu–yıldız tutarlılığı (0,2) + belirsizlik ağırlığı

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

12:51:55 G03-P | adım 366/1466 | dev Macro-F1 0.6655 (Nötr 0.372) | izleme 0.6361 ★
12:52:32 G03-P | adım 732/1466 | dev Macro-F1 0.6694 (Nötr 0.350) | izleme 0.6897 ★
12:53:09 G03-P | adım 1098/1466 | dev Macro-F1 0.6755 (Nötr 0.394) | izleme 0.7290 ★
12:53:45 G03-P | adım 1464/1466 | dev Macro-F1 0.6859 (Nötr 0.395) | izleme 0.7553 ★
12:53:48 G03-P | adım 1466/1466 | dev Macro-F1 0.6860 (Nötr 0.396) | izleme 0.7553 ★
12:53:56 ✔ G03-P: dev 0.6860 | val Macro-F1 0.6721 | Nötr F1 0.353 | Olumsuz F1 0.702 | 2.5 dk
12:53:56 ▶ G04-P [pilot] Yalnız 5 yıldız (CE5) → 3 sınıf olasılık birleşimi

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:54:32 G04-P | adım 366/1466 | dev Macro-F1 0.6182 (Nötr 0.181) | izleme 0.6051 ★
12:55:07 G04-P | adım 732/1466 | dev Macro-F1 0.6265 (Nötr 0.226) | izleme 0.6199 ★
12:55:42 G04-P | adım 1098/1466 | dev Macro-F1 0.6798 (Nötr 0.359) | izleme 0.7163 ★
12:56:16 G04-P | adım 1464/1466 | dev Macro-F1 0.6768 (Nötr 0.355) | izleme 0.7274
12:56:19 G04-P | adım 1466/1466 | dev Macro-F1 0.6768 (Nötr 0.355) | izleme 0.7274
12:56:19 G04-P: erken durdurma (sabır 2).
12:56:27 ✔ G04-P: dev 0.6798 | val Macro-F1 0.6711 | Nötr F1 0.343 | Olumsuz F1 0.703 | 2.4 dk
12:56:27 ▶ G05-P [pilot] Çok görevli CORAL (λ=0,5)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:57:04 G05-P | adım 366/1466 | dev Macro-F1 0.6466 (Nötr 0.356) | izleme 0.6369 ★
12:57:39 G05-P | adım 732/1466 | dev Macro-F1 0.6661 (Nötr 0.339) | izleme 0.6970 ★
12:58:15 G05-P | adım 1098/1466 | dev Macro-F1 0.6670 (Nötr 0.382) | izleme 0.7432 ★
12:58:50 G05-P | adım 1464/1466 | dev Macro-F1 0.6815 (Nötr 0.380) | izleme 0.7610 ★
12:58:53 G05-P | adım 1466/1466 | dev Macro-F1 0.6815 (Nötr 0.380) | izleme 0.7610
12:59:00 ✔ G05-P: dev 0.6815 | val Macro-F1 0.6816 | Nötr F1 0.377 | Olumsuz F1 0.707 | 2.4 dk
12:59:01 ▶ G06-P [pilot] Yalnız CORN yıldız → 3 sınıf birleşimi

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

12:59:39 G06-P | adım 366/1466 | dev Macro-F1 0.5628 (Nötr 0.067) | izleme 0.5577 ★
13:00:15 G06-P | adım 732/1466 | dev Macro-F1 0.5930 (Nötr 0.117) | izleme 0.6008 ★
13:00:52 G06-P | adım 1098/1466 | dev Macro-F1 0.6282 (Nötr 0.228) | izleme 0.7101 ★
13:01:28 G06-P | adım 1464/1466 | dev Macro-F1 0.6523 (Nötr 0.270) | izleme 0.7520 ★
13:01:31 G06-P | adım 1466/1466 | dev Macro-F1 0.6523 (Nötr 0.270) | izleme 0.7520
13:01:39 ✔ G06-P: dev 0.6523 | val Macro-F1 0.6475 | Nötr F1 0.273 | Olumsuz F1 0.701 | 2.5 dk
13:01:39 ▶ H01-P [pilot] CE(ağırlıklı) + 0,1·SupCon (τ=0,1, grup-farkında)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

13:02:16 H01-P | adım 366/1466 | dev Macro-F1 0.6622 (Nötr 0.350) | izleme 0.6571 ★
13:02:53 H01-P | adım 732/1466 | dev Macro-F1 0.6737 (Nötr 0.371) | izleme 0.7155 ★
13:03:28 H01-P | adım 1098/1466 | dev Macro-F1 0.6718 (Nötr 0.377) | izleme 0.7386
13:04:04 H01-P | adım 1464/1466 | dev Macro-F1 0.6849 (Nötr 0.372) | izleme 0.7839 ★
13:04:06 H01-P | adım 1466/1466 | dev Macro-F1 0.6849 (Nötr 0.372) | izleme 0.7839
13:04:14 ✔ H01-P: dev 0.6849 | val Macro-F1 0.6825 | Nötr F1 0.377 | Olumsuz F1 0.709 | 2.4 dk
13:04:14 ▶ H02-P [pilot] SupCon + sınıf-farkında parti 60/20/20 (ağırlıksız CE)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:05:05 H02-P | adım 366/1466 | dev Macro-F1 0.6689 (Nötr 0.355) | izleme 0.7108 ★
13:05:55 H02-P | adım 732/1466 | dev Macro-F1 0.6791 (Nötr 0.380) | izleme 0.7759 ★
13:06:44 H02-P | adım 1098/1466 | dev Macro-F1 0.6701 (Nötr 0.358) | izleme 0.8239
13:07:34 H02-P | adım 1464/1466 | dev Macro-F1 0.6794 (Nötr 0.369) | izleme 0.8392 ★
13:07:37 H02-P | adım 1466/1466 | dev Macro-F1 0.6794 (Nötr 0.369) | izleme 0.8392
13:07:44 ✔ H02-P: dev 0.6794 | val Macro-F1 0.6728 | Nötr F1 0.368 | Olumsuz F1 0.693 | 3.3 dk
13:07:45 ▶ H03-P [pilot] SupCon sıralı farkında (Olumsuz↔Olumlu negatif ağırlığı 2)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

13:08:22 H03-P | adım 366/1466 | dev Macro-F1 0.6732 (Nötr 0.373) | izleme 0.6712 ★
13:08:58 H03-P | adım 732/1466 | dev Macro-F1 0.6709 (Nötr 0.365) | izleme 0.7080
13:09:33 H03-P | adım 1098/1466 | dev Macro-F1 0.6710 (Nötr 0.388) | izleme 0.7419
13:09:33 H03-P: erken durdurma (sabır 2).
13:09:41 ✔ H03-P: dev 0.6732 | val Macro-F1 0.6597 | Nötr F1 0.346 | Olumsuz F1 0.671 | 1.8 dk
13:09:41 ▶ H04-P [pilot] İki aşamalı: 1. epok yalnız SupCon, sonra CE + SupCon

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:10:18 H04-P | adım 366/1466 | dev Macro-F1 0.4216 (Nötr 0.309) | izleme 0.4180 ★
13:10:54 H04-P | adım 732/1466 | dev Macro-F1 0.4143 (Nötr 0.305) | izleme 0.4164
13:11:30 H04-P | adım 1098/1466 | dev Macro-F1 0.6695 (Nötr 0.374) | izleme 0.7203 ★
13:12:06 H04-P | adım 1464/1466 | dev Macro-F1 0.6773 (Nötr 0.366) | izleme 0.7392 ★
13:12:09 H04-P | adım 1466/1466 | dev Macro-F1 0.6773 (Nötr 0.366) | izleme 0.7392
13:12:16 ✔ H04-P: dev 0.6773 | val Macro-F1 0.6671 | Nötr F1 0.349 | Olumsuz F1 0.690 | 2.4 dk
13:12:17 ▶ I01-P [pilot] Ampirik grup yumuşak hedefi (λ=1; yalnız fit gruplarından)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:12:53 I01-P | adım 366/1466 | dev Macro-F1 0.6703 (Nötr 0.376) | izleme 0.6746 ★
13:13:28 I01-P | adım 732/1466 | dev Macro-F1 0.6642 (Nötr 0.337) | izleme 0.7104
13:14:03 I01-P | adım 1098/1466 | dev Macro-F1 0.6745 (Nötr 0.392) | izleme 0.7364 ★
13:14:38 I01-P | adım 1464/1466 | dev Macro-F1 0.6784 (Nötr 0.378) | izleme 0.7768 ★
13:14:40 I01-P | adım 1466/1466 | dev Macro-F1 0.6784 (Nötr 0.378) | izleme 0.7768
13:14:48 ✔ I01-P: dev 0.6784 | val Macro-F1 0.6716 | Nötr F1 0.363 | Olumsuz F1 0.692 | 2.4 dk
13:14:48 ▶ I02-P [pilot] OOF şüpheli örnek ağırlığı 0,5 (sınıf içi)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:15:25 I02-P | adım 366/1466 | dev Macro-F1 0.6650 (Nötr 0.377) | izleme 0.6485 ★
13:16:00 I02-P | adım 732/1466 | dev Macro-F1 0.6707 (Nötr 0.360) | izleme 0.6929 ★
13:16:35 I02-P | adım 1098/1466 | dev Macro-F1 0.6712 (Nötr 0.380) | izleme 0.7400 ★
13:17:10 I02-P | adım 1464/1466 | dev Macro-F1 0.6877 (Nötr 0.389) | izleme 0.7486 ★
13:17:13 I02-P | adım 1466/1466 | dev Macro-F1 0.6877 (Nötr 0.389) | izleme 0.7486
13:17:20 ✔ I02-P: dev 0.6877 | val Macro-F1 0.6765 | Nötr F1 0.371 | Olumsuz F1 0.700 | 2.4 dk
13:17:21 ▶ I03-P [pilot] OOF yumuşak hedef 0,8·özgün + 0,2·OOF

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:17:57 I03-P | adım 366/1466 | dev Macro-F1 0.6679 (Nötr 0.377) | izleme 0.6741 ★
13:18:32 I03-P | adım 732/1466 | dev Macro-F1 0.6723 (Nötr 0.365) | izleme 0.7198 ★
13:19:07 I03-P | adım 1098/1466 | dev Macro-F1 0.6787 (Nötr 0.384) | izleme 0.7475 ★
13:19:42 I03-P | adım 1464/1466 | dev Macro-F1 0.6901 (Nötr 0.398) | izleme 0.7493 ★
13:19:45 I03-P | adım 1466/1466 | dev Macro-F1 0.6901 (Nötr 0.398) | izleme 0.7493
13:19:52 ✔ I03-P: dev 0.6901 | val Macro-F1 0.6747 | Nötr F1 0.363 | Olumsuz F1 0.702 | 2.4 dk
13:19:53 ▶ I04-P [pilot] Veri haritası: A00'ın 'zor' bölgesi ağırlık 0,5 (sınıf içi yüzdelik)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:20:29 I04-P | adım 366/1466 | dev Macro-F1 0.6556 (Nötr 0.371) | izleme 0.6583 ★
13:21:05 I04-P | adım 732/1466 | dev Macro-F1 0.6691 (Nötr 0.349) | izleme 0.7123 ★
13:21:40 I04-P | adım 1098/1466 | dev Macro-F1 0.6710 (Nötr 0.385) | izleme 0.7365 ★
13:22:15 I04-P | adım 1464/1466 | dev Macro-F1 0.6893 (Nötr 0.395) | izleme 0.7690 ★
13:22:17 I04-P | adım 1466/1466 | dev Macro-F1 0.6893 (Nötr 0.395) | izleme 0.7690
13:22:25 ✔ I04-P: dev 0.6893 | val Macro-F1 0.6756 | Nötr F1 0.371 | Olumsuz F1 0.694 | 2.4 dk
13:22:25 ▶ I05-P [pilot] Müfredat: OOF zorluğuna göre sınıf içi sıralı ağırlık 0,3→1 (ilk 1,5 epok)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

13:23:01 I05-P | adım 366/1466 | dev Macro-F1 0.6566 (Nötr 0.358) | izleme 0.6665 ★
13:23:37 I05-P | adım 732/1466 | dev Macro-F1 0.6632 (Nötr 0.349) | izleme 0.6861 ★
13:24:13 I05-P | adım 1098/1466 | dev Macro-F1 0.6701 (Nötr 0.389) | izleme 0.7311 ★
13:24:49 I05-P | adım 1464/1466 | dev Macro-F1 0.6880 (Nötr 0.391) | izleme 0.7507 ★
13:24:52 I05-P | adım 1466/1466 | dev Macro-F1 0.6880 (Nötr 0.391) | izleme 0.7507
13:24:59 ✔ I05-P: dev 0.6880 | val Macro-F1 0.6744 | Nötr F1 0.365 | Olumsuz F1 0.698 | 2.4 dk
13:25:00 ▶ A00 [full] Kontrollü referans: T02 tarifi (BERTurk cased, ağırlıklı CE p=0,5, 72 token, 3 epok)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

13:26:38 A00 | adım 1046/6279 | dev Macro-F1 0.6799 (Nötr 0.376) | izleme 0.7217 ★
13:28:12 A00 | adım 2092/6279 | dev Macro-F1 0.6922 (Nötr 0.386) | izleme 0.7476 ★
13:29:48 A00 | adım 3138/6279 | dev Macro-F1 0.6956 (Nötr 0.392) | izleme 0.7778 ★
13:31:22 A00 | adım 4184/6279 | dev Macro-F1 0.6907 (Nötr 0.374) | izleme 0.7828
13:32:56 A00 | adım 5230/6279 | dev Macro-F1 0.6976 (Nötr 0.372) | izleme 0.8279 ★
13:34:31 A00 | adım 6276/6279 | dev Macro-F1 0.6977 (Nötr 0.379) | izleme 0.8418
13:34:35 A00 | adım 6279/6279 | dev Macro-F1 0.6983 (Nötr 0.379) | izleme 0.8418 ★
13:34:45 ✔ A00: dev 0.6983 | val Macro-F1 0.6847 | Nötr F1 0.382 | Olumsuz F1 0.706 | 9.5 dk
13:34:45 ▶ E04 [full] R-Drop α=1 (≈2× hesap)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

13:37:03 E04 | adım 1046/6279 | dev Macro-F1 0.6856 (Nötr 0.385) | izleme 0.7177 ★
13:39:17 E04 | adım 2092/6279 | dev Macro-F1 0.6893 (Nötr 0.372) | izleme 0.7505 ★
13:41:33 E04 | adım 3138/6279 | dev Macro-F1 0.6981 (Nötr 0.386) | izleme 0.7780 ★
13:43:46 E04 | adım 4184/6279 | dev Macro-F1 0.6927 (Nötr 0.371) | izleme 0.8014
13:45:59 E04 | adım 5230/6279 | dev Macro-F1 0.6924 (Nötr 0.370) | izleme 0.8479
13:45:59 E04: erken durdurma (sabır 2).
13:46:09 ✔ E04: dev 0.6981 | val Macro-F1 0.6877 | Nötr F1 0.387 | Olumsuz F1 0.716 | 11.2 dk
13:46:09 ▶ G01 [full] Çok görevli CORN yıldız (λ=0,5)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

13:47:52 G01 | adım 1046/6279 | dev Macro-F1 0.6656 (Nötr 0.362) | izleme 0.7195 ★
13:49:31 G01 | adım 2092/6279 | dev Macro-F1 0.6902 (Nötr 0.365) | izleme 0.7445 ★
13:51:11 G01 | adım 3138/6279 | dev Macro-F1 0.6939 (Nötr 0.388) | izleme 0.7806 ★
13:52:50 G01 | adım 4184/6279 | dev Macro-F1 0.6942 (Nötr 0.375) | izleme 0.7961 ★
13:54:29 G01 | adım 5230/6279 | dev Macro-F1 0.7019 (Nötr 0.401) | izleme 0.8361 ★
13:56:09 G01 | adım 6276/6279 | dev Macro-F1 0.7003 (Nötr 0.392) | izleme 0.8472
13:56:12 G01 | adım 6279/6279 | dev Macro-F1 0.7003 (Nötr 0.392) | izleme 0.8472
13:56:12 G01: erken durdurma (sabır 2).
13:56:22 ✔ G01: dev 0.7019 | val Macro-F1 0.6834 | Nötr F1 0.380 | Olumsuz F1 0.705 | 10.0 dk
13:56:22 ▶ E03 [full] Çoklu örnek dropout ×5 (başlık dropout 0,3)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

13:58:03 E03 | adım 1046/6279 | dev Macro-F1 0.6728 (Nötr 0.382) | izleme 0.7118 ★
13:59:41 E03 | adım 2092/6279 | dev Macro-F1 0.6876 (Nötr 0.376) | izleme 0.7482 ★
14:01:18 E03 | adım 3138/6279 | dev Macro-F1 0.6934 (Nötr 0.373) | izleme 0.7712 ★
14:02:55 E03 | adım 4184/6279 | dev Macro-F1 0.6912 (Nötr 0.364) | izleme 0.8015
14:04:33 E03 | adım 5230/6279 | dev Macro-F1 0.7025 (Nötr 0.385) | izleme 0.8312 ★
14:06:10 E03 | adım 6276/6279 | dev Macro-F1 0.7028 (Nötr 0.394) | izleme 0.8507 ★
14:06:14 E03 | adım 6279/6279 | dev Macro-F1 0.7028 (Nötr 0.394) | izleme 0.8507
14:06:23 ✔ E03: dev 0.7028 | val Macro-F1 0.6911 | Nötr F1 0.393 | Olumsuz F1 0.715 | 9.8 dk
14:06:24 ▶ D01 [full] BERTurk 128k cased

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-128k-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

14:08:35 D01 | adım 1046/6279 | dev Macro-F1 0.6821 (Nötr 0.405) | izleme 0.7046 ★
14:10:43 D01 | adım 2092/6279 | dev Macro-F1 0.6838 (Nötr 0.373) | izleme 0.7358 ★
14:12:52 D01 | adım 3138/6279 | dev Macro-F1 0.6949 (Nötr 0.370) | izleme 0.7715 ★
14:15:00 D01 | adım 4184/6279 | dev Macro-F1 0.7036 (Nötr 0.404) | izleme 0.8013 ★
14:17:07 D01 | adım 5230/6279 | dev Macro-F1 0.6945 (Nötr 0.364) | izleme 0.8299
14:19:14 D01 | adım 6276/6279 | dev Macro-F1 0.6951 (Nötr 0.368) | izleme 0.8346
14:19:14 D01: erken durdurma (sabır 2).
14:19:24 ✔ D01: dev 0.7036 | val Macro-F1 0.6845 | Nötr F1 0.386 | Olumsuz F1 0.705 | 12.8 dk
14:19:25 ▶ I03 [full] OOF yumuşak hedef 0,8·özgün + 0,2·OOF

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

14:21:03 I03 | adım 1046/6279 | dev Macro-F1 0.6809 (Nötr 0.373) | izleme 0.7230 ★
14:22:38 I03 | adım 2092/6279 | dev Macro-F1 0.6962 (Nötr 0.381) | izleme 0.7545 ★
14:24:13 I03 | adım 3138/6279 | dev Macro-F1 0.6983 (Nötr 0.384) | izleme 0.7859 ★
14:25:47 I03 | adım 4184/6279 | dev Macro-F1 0.6832 (Nötr 0.359) | izleme 0.7880
14:27:23 I03 | adım 5230/6279 | dev Macro-F1 0.7021 (Nötr 0.388) | izleme 0.8288 ★
14:28:57 I03 | adım 6276/6279 | dev Macro-F1 0.6997 (Nötr 0.380) | izleme 0.8427
14:29:00 I03 | adım 6279/6279 | dev Macro-F1 0.6990 (Nötr 0.379) | izleme 0.8427
14:29:00 I03: erken durdurma (sabır 2).
14:29:10 ✔ I03: dev 0.7021 | val Macro-F1 0.6833 | Nötr F1 0.372 | Olumsuz F1 0.714 | 9.5 dk
14:29:10 ▶ I04 [full] Veri haritası: A00'ın 'zor' bölgesi ağırlık 0,5 (sınıf içi yüzdelik)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

14:30:48 I04 | adım 1046/6279 | dev Macro-F1 0.6709 (Nötr 0.357) | izleme 0.7239 ★
14:32:23 I04 | adım 2092/6279 | dev Macro-F1 0.6900 (Nötr 0.364) | izleme 0.7443 ★
14:33:59 I04 | adım 3138/6279 | dev Macro-F1 0.6921 (Nötr 0.368) | izleme 0.7885 ★
14:35:33 I04 | adım 4184/6279 | dev Macro-F1 0.6860 (Nötr 0.354) | izleme 0.7888
14:37:08 I04 | adım 5230/6279 | dev Macro-F1 0.6968 (Nötr 0.368) | izleme 0.8333 ★
14:38:42 I04 | adım 6276/6279 | dev Macro-F1 0.6966 (Nötr 0.372) | izleme 0.8386
14:38:46 I04 | adım 6279/6279 | dev Macro-F1 0.6964 (Nötr 0.371) | izleme 0.8386
14:38:46 I04: erken durdurma (sabır 2).
14:38:55 ✔ I04: dev 0.6968 | val Macro-F1 0.6757 | Nötr F1 0.360 | Olumsuz F1 0.702 | 9.5 dk
14:38:56 ▶ D02 [full] Türkçe ELECTRA base (LR 5e-5)

Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
[transformers] ElectraModel LOAD REPORT from: dbmdz/electra-base-turkish-cased-discriminator
Key                                               | Status     |  | 
--------------------------------------------------+------------+--+-
discriminator_predictions.dense_prediction.bias   | UNEXPECTED |  | 
discriminator_predictions.dense_prediction.weight | UNEXPECTED |  | 
discriminator_predictions.dense.bias              | UNEXPECTED |  | 
discriminator_predictions.dense.weight            | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

14:40:35 D02 | adım 1046/6279 | dev Macro-F1 0.6592 (Nötr 0.351) | izleme 0.6877 ★
14:42:09 D02 | adım 2092/6279 | dev Macro-F1 0.6695 (Nötr 0.313) | izleme 0.7199 ★
14:43:44 D02 | adım 3138/6279 | dev Macro-F1 0.7008 (Nötr 0.400) | izleme 0.7720 ★
14:45:17 D02 | adım 4184/6279 | dev Macro-F1 0.6909 (Nötr 0.374) | izleme 0.7746
14:46:50 D02 | adım 5230/6279 | dev Macro-F1 0.6903 (Nötr 0.370) | izleme 0.8352
14:46:50 D02: erken durdurma (sabır 2).
14:47:00 ✔ D02: dev 0.7008 | val Macro-F1 0.6873 | Nötr F1 0.389 | Olumsuz F1 0.709 | 7.8 dk
14:47:00 ▶ C08 [full] Symmetric CE (α=1, β=0,5) + T02 ağırlıkları

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

14:48:38 C08 | adım 1046/6279 | dev Macro-F1 0.6809 (Nötr 0.374) | izleme 0.7206 ★
14:50:13 C08 | adım 2092/6279 | dev Macro-F1 0.6847 (Nötr 0.355) | izleme 0.7399 ★
14:51:49 C08 | adım 3138/6279 | dev Macro-F1 0.6904 (Nötr 0.373) | izleme 0.7835 ★
14:53:24 C08 | adım 4184/6279 | dev Macro-F1 0.6950 (Nötr 0.375) | izleme 0.8022 ★
14:54:59 C08 | adım 5230/6279 | dev Macro-F1 0.6938 (Nötr 0.369) | izleme 0.8269
14:56:34 C08 | adım 6276/6279 | dev Macro-F1 0.6965 (Nötr 0.373) | izleme 0.8350 ★
14:56:38 C08 | adım 6279/6279 | dev Macro-F1 0.6958 (Nötr 0.373) | izleme 0.8350
14:56:47 ✔ C08: dev 0.6965 | val Macro-F1 0.6768 | Nötr F1 0.363 | Olumsuz F1 0.700 | 9.6 dk
14:56:48 ▶ G03 [full] Çok görevli CE5 + duygu–yıldız tutarlılığı (0,2) + belirsizlik ağırlığı

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

14:58:30 G03 | adım 1046/6279 | dev Macro-F1 0.6800 (Nötr 0.380) | izleme 0.7094 ★
15:00:08 G03 | adım 2092/6279 | dev Macro-F1 0.6835 (Nötr 0.354) | izleme 0.7441 ★
15:01:47 G03 | adım 3138/6279 | dev Macro-F1 0.6833 (Nötr 0.365) | izleme 0.7802
15:03:27 G03 | adım 4184/6279 | dev Macro-F1 0.6942 (Nötr 0.371) | izleme 0.7995 ★
15:05:06 G03 | adım 5230/6279 | dev Macro-F1 0.6971 (Nötr 0.372) | izleme 0.8291 ★
15:06:45 G03 | adım 6276/6279 | dev Macro-F1 0.6910 (Nötr 0.370) | izleme 0.8429
15:06:48 G03 | adım 6279/6279 | dev Macro-F1 0.6910 (Nötr 0.370) | izleme 0.8429
15:06:48 G03: erken durdurma (sabır 2).
15:06:58 ✔ G03: dev 0.6971 | val Macro-F1 0.6872 | Nötr F1 0.380 | Olumsuz F1 0.716 | 10.0 dk
15:06:58 ▶ B05 [full] Sınıf-farkında parti 60/20/20

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

15:09:15 B05 | adım 1046/6279 | dev Macro-F1 0.6629 (Nötr 0.334) | izleme 0.7045 ★
15:11:30 B05 | adım 2092/6279 | dev Macro-F1 0.6838 (Nötr 0.372) | izleme 0.8046 ★
15:13:44 B05 | adım 3138/6279 | dev Macro-F1 0.6889 (Nötr 0.375) | izleme 0.8588 ★
15:15:59 B05 | adım 4184/6279 | dev Macro-F1 0.6868 (Nötr 0.368) | izleme 0.8748
15:18:12 B05 | adım 5230/6279 | dev Macro-F1 0.6850 (Nötr 0.362) | izleme 0.8931
15:18:12 B05: erken durdurma (sabır 2).
15:18:21 ✔ B05: dev 0.6889 | val Macro-F1 0.6845 | Nötr F1 0.380 | Olumsuz F1 0.713 | 11.2 dk
15:18:22 ▶ D01-S43 [seed] BERTurk 128k cased

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-128k-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

15:20:33 D01-S43 | adım 1046/6279 | dev Macro-F1 0.6741 (Nötr 0.341) | izleme 0.6921 ★
15:22:41 D01-S43 | adım 2092/6279 | dev Macro-F1 0.6778 (Nötr 0.367) | izleme 0.7282 ★
15:24:50 D01-S43 | adım 3138/6279 | dev Macro-F1 0.6906 (Nötr 0.380) | izleme 0.7626 ★
15:26:56 D01-S43 | adım 4184/6279 | dev Macro-F1 0.6833 (Nötr 0.377) | izleme 0.7861
15:29:04 D01-S43 | adım 5230/6279 | dev Macro-F1 0.6957 (Nötr 0.373) | izleme 0.8214 ★
15:31:13 D01-S43 | adım 6276/6279 | dev Macro-F1 0.7007 (Nötr 0.385) | izleme 0.8236 ★
15:31:16 D01-S43 | adım 6279/6279 | dev Macro-F1 0.7007 (Nötr 0.385) | izleme 0.8236
15:31:26 ✔ D01-S43: dev 0.7007 | val Macro-F1 0.6842 | Nötr F1 0.378 | Olumsuz F1 0.710 | 12.8 dk
15:31:26 ▶ A00-S43 [seed] Kontrollü referans: T02 tarifi (BERTurk cased, ağırlıklı CE p=0,5, 72 token, 3 epok)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

15:33:04 A00-S43 | adım 1046/6279 | dev Macro-F1 0.6779 (Nötr 0.360) | izleme 0.7231 ★
15:34:39 A00-S43 | adım 2092/6279 | dev Macro-F1 0.6758 (Nötr 0.362) | izleme 0.7359
15:36:14 A00-S43 | adım 3138/6279 | dev Macro-F1 0.6789 (Nötr 0.335) | izleme 0.7731 ★
15:37:49 A00-S43 | adım 4184/6279 | dev Macro-F1 0.6847 (Nötr 0.350) | izleme 0.8034 ★
15:39:24 A00-S43 | adım 5230/6279 | dev Macro-F1 0.6862 (Nötr 0.370) | izleme 0.8410 ★
15:41:00 A00-S43 | adım 6276/6279 | dev Macro-F1 0.6927 (Nötr 0.387) | izleme 0.8446 ★
15:41:03 A00-S43 | adım 6279/6279 | dev Macro-F1 0.6927 (Nötr 0.387) | izleme 0.8446
15:41:13 ✔ A00-S43: dev 0.6927 | val Macro-F1 0.6885 | Nötr F1 0.382 | Olumsuz F1 0.718 | 9.6 dk
15:41:13 ▶ D01-S44 [seed] BERTurk 128k cased

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-128k-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
/content/g37_paket/src/sentimenttr/lab/trainer.py:540: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()

15:43:24 D01-S44 | adım 1046/6279 | dev Macro-F1 0.6387 (Nötr 0.281) | izleme 0.6752 ★
15:45:33 D01-S44 | adım 2092/6279 | dev Macro-F1 0.6816 (Nötr 0.340) | izleme 0.7222 ★
15:47:39 D01-S44 | adım 3138/6279 | dev Macro-F1 0.6815 (Nötr 0.359) | izleme 0.7838
15:49:48 D01-S44 | adım 4184/6279 | dev Macro-F1 0.6996 (Nötr 0.401) | izleme 0.7838 ★
15:51:55 D01-S44 | adım 5230/6279 | dev Macro-F1 0.6935 (Nötr 0.377) | izleme 0.8270
15:54:02 D01-S44 | adım 6276/6279 | dev Macro-F1 0.6935 (Nötr 0.378) | izleme 0.8398
15:54:02 D01-S44: erken durdurma (sabır 2).
15:54:12 ✔ D01-S44: dev 0.6996 | val Macro-F1 0.6852 | Nötr F1 0.371 | Olumsuz F1 0.724 | 12.8 dk
15:54:13 ▶ A00-S44 [seed] Kontrollü referans: T02 tarifi (BERTurk cased, ağırlıklı CE p=0,5, 72 token, 3 epok)

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
[transformers] BertModel LOAD REPORT from: dbmdz/bert-base-turkish-cased
Key                                        | Status     |  | 
-------------------------------------------+------------+--+-
cls.seq_relationship.weight                | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.weight | UNEXPECTED |  | 
cls.seq_relationship.bias                  | UNEXPECTED |  | 
cls.predictions.transform.dense.bias       | UNEXPECTED |  | 
cls.predictions.transform.dense.weight     | UNEXPECTED |  | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED |  | 
cls.predictions.bias                       | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.

15:55:51 A00-S44 | adım 1046/6279 | dev Macro-F1 0.6775 (Nötr 0.371) | izleme 0.7129 ★
15:57:26 A00-S44 | adım 2092/6279 | dev Macro-F1 0.6877 (Nötr 0.377) | izleme 0.7418 ★
15:59:00 A00-S44 | adım 3138/6279 | dev Macro-F1 0.6818 (Nötr 0.374) | izleme 0.7708
16:00:35 A00-S44 | adım 4184/6279 | dev Macro-F1 0.6875 (Nötr 0.350) | izleme 0.8072
16:00:35 A00-S44: erken durdurma (sabır 2).
16:00:44 ✔ A00-S44: dev 0.6877 | val Macro-F1 0.6851 | Nötr F1 0.374 | Olumsuz F1 0.717 | 6.3 dk
16:00:45 Profil EXTENDED_RESEARCH: planlanan tüm koşular tamamlandı.
```


## [52] 29. Merkezi sonuç tablosu


### Hücre 53 (exec 59)
```text
Analiz aşaması: full | referans: A00 | tamamlanan 11 koşu | başarısız: []

[TABLO] tablolar/h53_t1.csv  (11 satır)
   deney                                           açıklama  dev_macro_f1  \
28   D01                                 BERTurk 128k cased        0.7036   
40   E03        Çoklu örnek dropout ×5 (başlık dropout 0,3)        0.7028   
70   I03              OOF yumuşak hedef 0,8·özgün + 0,2·OOF        0.7021   
52   G01                    Çok görevli CORN yıldız (λ=0,5)        0.7019   
32   D02                      Türkçe ELECTRA base (LR 5e-5)        0.7008   
0    A00  Kontrollü referans: T02 tarifi (BERTurk cased,...        0.6983   
42   E04                             R-Drop α=1 (≈2× hesap)        0.6981   
56   G03  Çok görevli CE5 + duygu–yıldız tutarlılığı (0,...        0.6971   
72   I04  Veri haritası: A00'ın 'zor' bölgesi ağırlık 0,...        0.6968   
24   C08        Symmetric CE (α=1, β=0,5) + T02 ağırlıkları        0.6965   
9    B05                      Sınıf-farkında parti 60/20/20        0.6889   

    val_macro_f1  val_f1_Olumsuz  val_f1_Nötr  val_f1_Olumlu  \
28        0.6845          0.7047       0.3859         0.9629   
40        0.6911          0.7149       0.3927         0.9657   
70        0.6833          0.7143       0.3722         0.9635   
52        0.6834          0.7051       0.3802         0.9647   
32        0.6873          0.7090       0.3890         0.9641   
0         0.6847          0.7057       0.3819         0.9665   
42        0.6877          0.7162       0.3869         0.9600   
56        0.6872          0.7155       0.3804         0.9655   
72        0.6757          0.7020       0.3598         0.9653   
24        0.6768          0.7002       0.3628         0.9675   
9         0.6845          0.7128       0.3801         0.9604   

    val_balanced_accuracy  val_accuracy  val_ece_ts  genelleme_açığı  \
28                 0.7034        0.9138      0.0264           0.0977   
40                 0.7032        0.9205      0.0214           0.1479   
70                 0.7071        0.9157      0.0195           0.1267   
52                 0.6999        0.9175      0.0155           0.1342   
32                 0.7028        0.9169      0.0172           0.0712   
0                  0.6977        0.9207      0.0228           0.1435   
42                 0.7208        0.9098      0.0213           0.0799   
56                 0.7070        0.9194      0.0156           0.1320   
72                 0.6873        0.9184      0.0214           0.1366   
24                 0.6804        0.9227      0.0312           0.1386   
9                  0.7165        0.9107      0.0143           0.1698   

    Δdev_macro_f1  Δval_macro_f1  Δval_f1_Nötr  eğitim_dk  gpu_gb  
28         0.0053        -0.0002        0.0040       12.8    4.19  
40         0.0045         0.0064        0.0108        9.8    2.96  
70         0.0038        -0.0014       -0.0097        9.5    2.96  
52         0.0036        -0.0013       -0.0017       10.0    2.96  
32         0.0025         0.0026        0.0071        7.8    2.95  
0          0.0000         0.0000        0.0000        9.5    2.96  
42        -0.0002         0.0030        0.0050       11.2    3.88  
56        -0.0012         0.0025       -0.0015       10.0    2.96  
72        -0.0015        -0.0090       -0.0221        9.5    2.96  
24        -0.0018        -0.0079       -0.0191        9.6    2.96  
9         -0.0094        -0.0002       -0.0018       11.2    2.96  
[GRAFİK] grafikler/h53_g1.png
[GRAFİK] grafikler/h53_g2.png
```


## [54] 30. Öğrenme eğrileri ve aşırı öğrenme analizi


### Hücre 55 (exec 60)
```text
[GRAFİK] grafikler/h55_g1.png
[GRAFİK] grafikler/h55_g2.png
[GRAFİK] grafikler/h55_g3.png
[GRAFİK] grafikler/h55_g4.png
[GRAFİK] grafikler/h55_g5.png
[GRAFİK] grafikler/h55_g6.png
[TABLO] tablolar/h55_t1.csv  (11 satır)
   deney  genelleme_açığı  en_iyi_epok  adım  son_adımda_en_iyi  erken_durdu
1    B05           0.1698        1.499  5230              False         True
5    E03           0.1479        2.999  6279              False        False
0    A00           0.1435        3.000  6279               True        False
2    C08           0.1386        2.999  6279              False        False
10   I04           0.1366        2.499  6279              False         True
7    G01           0.1342        2.499  6279              False         True
8    G03           0.1320        2.499  6279              False         True
9    I03           0.1267        2.499  6279              False         True
3    D01           0.0977        1.999  6276              False         True
6    E04           0.0799        1.499  5230              False         True
4    D02           0.0712        1.499  5230              False         True
[TABLO] tablolar/h55_t2.csv  (3 satır)
region    belirsiz  diğer  kolay    zor
label_id                               
Nötr          0.25  0.394   0.12  0.236
Olumlu        0.25  0.492   0.25  0.008
Olumsuz       0.25  0.407   0.25  0.093
[GRAFİK] grafikler/h55_g7.png
```


## [56] 31. Sınıf bazlı hata analizi


### Hücre 57 (exec 61)
```text
[GRAFİK] grafikler/h57_g1.png
A00: Nötr duyarlılığı örüntüye göre: {'zitlik_baglaci': 0.491, 'olumsuzlama': 0.568, 'kararsizlik': 0.788, 'beklenti_karsilastirma': 0.387, 'olumlu_ipucu': 0.256, 'olumsuz_ipucu': 0.406, 'kargo_hizmet': 0.358, 'urun_ozellik': 0.388, 'emoji': 0.136, 'cok_kisa_3_kelime': 0.397, 'karisik_kutup': 0.423, 'iki_yonlu_degerlendirme': 0.3, 'turkce_karakter_yok': 0.396}
A00: uzunluk dilimine göre Macro-F1: {'1–3': 0.657, '4–8': 0.697, '9–20': 0.698, '21–50': 0.648, '50+': 0.618}
A00: çelişkili gruplarda doğruluk 0.844 | diğerlerinde 0.924

[GRAFİK] grafikler/h57_g2.png
D01: Nötr duyarlılığı örüntüye göre: {'zitlik_baglaci': 0.59, 'olumsuzlama': 0.659, 'kararsizlik': 0.869, 'beklenti_karsilastirma': 0.581, 'olumlu_ipucu': 0.271, 'olumsuz_ipucu': 0.552, 'kargo_hizmet': 0.537, 'urun_ozellik': 0.47, 'emoji': 0.136, 'cok_kisa_3_kelime': 0.432, 'karisik_kutup': 0.5, 'iki_yonlu_degerlendirme': 0.475, 'turkce_karakter_yok': 0.491}
D01: uzunluk dilimine göre Macro-F1: {'1–3': 0.667, '4–8': 0.691, '9–20': 0.7, '21–50': 0.644, '50+': 0.811}
D01: çelişkili gruplarda doğruluk 0.844 | diğerlerinde 0.917
```


## [58] 32. Kalibrasyon ve seçici tahmin


### Hücre 59 (exec 62)
```text
A00 ECE önce 0.0308 | sonra 0.0228 | AURC 0.0142
D01 ECE önce 0.0273 | sonra 0.0264 | AURC 0.0143

[GRAFİK] grafikler/h59_g1.png
[GRAFİK] grafikler/h59_g2.png
[GRAFİK] grafikler/h59_g3.png
```


## [60] 33. Karar kuralları (yalnızca dev'de uydurulur)


### Hücre 61 (exec 63)
```text
[TABLO] tablolar/h61_t1.csv  (6 satır)
  deney             kural  val_macro_f1  dev_skoru
0   A00            argmax        0.6847        NaN
1   A00  ofset [0.4, 0.6]        0.6850    0.70300
2   A00     sıralı medyan        0.6869        NaN
3   D01            argmax        0.6845        NaN
4   D01  ofset [0.1, 0.0]        0.6851    0.70224
5   D01     sıralı medyan        0.6848        NaN
```


## [62] 34. Topluluklar


### Hücre 63 (exec 64)
```text
[TABLO] tablolar/h63_t1.csv  (4 satır)
                               yöntem                üyeler  val_macro_f1
0                    en iyi tek model                   D01        0.6845
1                       eşit ortalama  [D01, E03, I03, G01]        0.6871
2  dev ağırlıklı [0.4, 0.2, 0.1, 0.3]  [D01, E03, I03, G01]        0.6879
3          dev üst-öğrenici (iyimser)  [D01, E03, I03, G01]        0.6444
Çeşitlilik (ilk iki üye): {'disagreement': 0.0356135180889084, 'error_correlation': 0.7990763969270661}
```


## [64] 35. Ablasyon ve kontrollü birleşimler


### Hücre 65 (exec 65)
```text
[GRAFİK] grafikler/h65_g1.png
Tam eğitimde faktör kazananları: [{'id': 'D01', 'family': 'D', 'gain': 0.005252000639638932}]
Önerilen birleşimler: []
```


## [66] 36. Tohum kararlılığı ve istatistiksel testler


### Hücre 67 (exec 66)
```text
[TABLO] tablolar/h67_t1.csv  (21 satır)
   aday referans      diff                                              ci95  \
4   E03      A00  0.006406    [-0.0025836327098573892, 0.015361018400025848]   
5   E04      A00  0.003004     [-0.005964142763303556, 0.012058533294685689]   
3   D02      A00  0.002658     [-0.009475164279798044, 0.014756157481614926]   
7   G03      A00  0.002467     [-0.006722837626590394, 0.011351671875202285]   
2   D01      A00 -0.000159        [-0.011295894344087945, 0.010704712222052]   
0   B05      A00 -0.000212     [-0.010875535782717776, 0.010496280492984702]   
15  E03      T02 -0.001125     [-0.010646227613394793, 0.008025830076799243]   
6   G01      A00 -0.001335    [-0.009948909524528043, 0.0069206179200034775]   
8   I03      A00 -0.001382     [-0.009843395661360393, 0.006651110687926541]   
16  E04      T02 -0.004527     [-0.013348556471845291, 0.004842212220671138]   
14  D02      T02 -0.004873     [-0.01727908354271904, 0.0069831407407762525]   
18  G03      T02 -0.005064     [-0.015432945970010287, 0.004809697393684459]   
10  A00      T02 -0.007531    [-0.017015327875895717, 0.0013984592902528895]   
13  D01      T02 -0.007690    [-0.018351722471563078, 0.0023333308395336325]   
11  B05      T02 -0.007743    [-0.017950188318737955, 0.0025940424111543666]   
1   C08      A00 -0.007862    [-0.016896815978683772, 0.0009687410093288455]   
17  G01      T02 -0.008866  [-0.018237994589734498, -0.00012750179431205146]   
19  I03      T02 -0.008913   [-0.01876012997828577, -0.00013627431892530736]   
9   I04      A00 -0.008995   [-0.017373285361604547, -0.0010970464097085954]   
12  C08      T02 -0.015392    [-0.025707683280048556, -0.005669752804597971]   
20  I04      T02 -0.016525     [-0.02621285528062136, -0.007391171139939893]   

    p_tek_yönlü  Nötr_farkı  mcnemar_p (doğruluk)  p_holm  
4      0.079460    0.010823          8.597229e-01     1.0  
5      0.265867    0.005057          1.238453e-16     1.0  
3      0.331334    0.007158          7.997139e-03     1.0  
7      0.303348   -0.001447          2.283654e-01     1.0  
2      0.499250    0.004097          4.999211e-07     1.0  
0      0.512244   -0.001719          2.258067e-13     1.0  
15     0.602199    0.002147          3.464412e-01     1.0  
6      0.623188   -0.001694          3.483616e-03     1.0  
8      0.630185   -0.009680          2.186211e-06     1.0  
16     0.826087   -0.003618          1.007569e-17     1.0  
14     0.792604   -0.001517          1.595873e-03     1.0  
18     0.849075   -0.010122          7.018323e-02     1.0  
10     0.942529   -0.008675          4.603570e-01     1.0  
13     0.925037   -0.004579          1.613053e-08     1.0  
11     0.930035   -0.010394          3.093494e-15     1.0  
1      0.961519   -0.019024          6.922340e-02     1.0  
17     0.976012   -0.010370          4.945885e-04     1.0  
19     0.975512   -0.018356          7.019585e-07     1.0  
9      0.987006   -0.022087          1.968680e-02     1.0  
12     0.998501   -0.027699          3.876622e-01     1.0  
20     1.000000   -0.030762          7.353297e-03     1.0  
[GRAFİK] grafikler/h67_g1.png
[TABLO] tablolar/h67_t2.csv  (2 satır)
       n      mean       std       min       max
A00  3.0  0.686102  0.002071  0.684686  0.688478
D01  3.0  0.684669  0.000523  0.684232  0.685248
[GRAFİK] grafikler/h67_g2.png
```


## [68] 37. Beş yıldız ve sıralı metrikler


### Hücre 69 (exec 67)
```text
[TABLO] tablolar/h69_t1.csv  (2 satır)
  deney başlık     acc  macro_f1     MAE     QWK            QWK_GA  \
0   G01   corn  0.8180    0.4356  0.2512  0.7520  [0.7354, 0.7668]   
1   G03    ce5  0.7997    0.4965  0.2568  0.7731  [0.7596, 0.7858]   

   5→3 Macro-F1  
0        0.6583  
1        0.6750
```


## [70] 38. Temsil analizi (gömme uzayı)


### Hücre 71 (exec 68)
```text
A00 {'intra_class_dispersion': {'Olumsuz': 0.32, 'Nötr': 0.3742, 'Olumlu': 0.0873}, 'centroid_cosine_distance': {'0-1': 0.7771, '0-2': 1.3612, '1-2': 0.3612}, 'separation_ratio': 3.1981}

[GRAFİK] grafikler/h71_g1.png
D01 {'intra_class_dispersion': {'Olumsuz': 0.17, 'Nötr': 0.2299, 'Olumlu': 0.071}, 'centroid_cosine_distance': {'0-1': 0.2754, '0-2': 0.816, '1-2': 0.3223}, 'separation_ratio': 3.0023}

[GRAFİK] grafikler/h71_g2.png
```


## [72] 39. Çok hedefli model seçimi, sonuç yorumu ve dışa aktarma


### Hücre 73 (exec 69)
```text
Pareto önü: ['A00', 'B05', 'C08', 'D01', 'D02', 'E03', 'E04', 'G01', 'G03', 'I03'] | dev'de en iyi: D01
Hiçbir aday T02'yi güvenilir biçimde geçmedi → T02 korunur.

[GRAFİK] grafikler/h73_g1.png
Sonuç paketi: {'zip': '/content/g37_sonuclar_EXTENDED_RESEARCH_20261213_1605.zip', 'files': 948, 'mb': 1452.9, 'sha256': 'a3d59b2db7e48c3ef86a1767b69af93ea64ce1b17c861f37d7f6849fdef1253a'}

<IPython.core.display.Javascript object>
<IPython.core.display.Javascript object>
```


## [74] 40. Kontrol noktası ve devam (resume) talimatları


### Hücre 75 (exec 70)
```text
[TABLO] tablolar/h75_t1.csv  (11 satır)
         koşu       durum kontrol_noktası_adımı
0         A00  tamamlandı                  None
1       A00-P  tamamlandı                  None
2     A00-S43  tamamlandı                  None
3     A00-S44  tamamlandı                  None
4   A00-SMOKE  tamamlandı                  None
..        ...         ...                   ...
74      I05-P  tamamlandı                  None
75      P01-P  tamamlandı                  None
76  P01-SMOKE  tamamlandı                  None
77      P02-P  tamamlandı                  None
78      P03-P  tamamlandı                  None

[79 rows x 3 columns]
Son profil: {"profile": "EXTENDED_RESEARCH", "custom_ids": ["A00", "C03", "G01"], "custom_stage": "full"}
Boş disk: 234.3 GB
```
