# G00 — Onaylı Uygulama Planı ve Gereksinim İzlenebilirliği

Bu belge G00 keşif raporunun onaylanan özetidir. Gereksinimler araştırma hedefleri,
proje gereksinimleri ve deney yöntemine dayanır; kişisel akademik belgeler depoya eklenmez.

## 1. Onaylanan kararlar

| Karar | Gerekçe |
|---|---|
| Tamamen yerel geliştirme (VS Code + Claude Code) | i9-13900H / 20 iş parçacığı yeterli; GPU gereken adım yok; SQLite, test ve Streamlit yerelde doğal |
| Proje konumu SentimentTR (D: sürücüsü) | C: diskinde 1,97 GB, D: diskinde 404,64 GB boş alan (G01.1 denetimi) |
| Python 3.12.3, proje içi `.venv` | Doğrulanmış kurulum; tekrarlanabilirlik |
| Veri kaynağı: *Trendyol Product Reviews and Ratings Dataset* (Kaggle, alpsencerzdemir) | G02'de kaynak, bütünlük ve şema doğrulanacak |
| Derin öğrenme / BERT / harici LLM API yok | GPU yok, bir günlük süre, araştırma sorusu TF-IDF karşılaştırması |
| Sabit tohum `RANDOM_SEED = 42` | Tekrarlanabilirlik |

## 2. G00'da ölçülen veri bulguları (yerel kopya, salt okunur)

| Ölçüt | Başlangıç gereksinimi | G00 ölçümü |
|---|---|---|
| Yorum / ürün | 110.180 / 735 | 110.180 / 735 |
| Eksik değer | yok | 0 |
| Olumlu / olumsuz / nötr (%) | 89,8 / 5,4 / 4,8 | 89,80 / 5,43 / 4,77 |
| Birebir tekrar | 3.876 | 3.876 |
| Farklı puanla yinelenen yorum | 978 | Yeniden üretilemedi: ham metin 925 grup, normalize metin 987 grup, ürün+metin 290 grup |

Açık konu: **978 değerinin tanımı G03'te netleştirilecek** ve raporda düzeltilecek.

## 3. Gereksinim izlenebilirlik matrisi

| # | Proje gereksinimi | Görev | Doğrulama |
|---|---|---|---|
| R1 | Üç sınıf: 1–2 olumsuz, 3 nötr, 4–5 olumlu | G04+05 | Birim testi, S2 çıktısı |
| R2 | Bronze / Silver / Gold, SQLite | G04+05 | Şema testi, satır korunumu |
| R3 | Gold alanları: review_id, product_name, review_body, clean_text, review_rating, sentiment_label, char_len, split | G04+05, G06 | Şema testi, veri sözlüğü |
| R4 | S1, S2, S3 SQL sorguları | G04+05 | `sql/` + CSV çıktıları, toplam = Gold satır sayısı |
| R5 | Kişisel bilgi maskeleme; ham veri paylaşılmaz | G04+05, G15 | Maskeleme testi, `.gitignore` testi |
| R6 | Türkçe karakter ve olumsuzluk korunması | G04+05 | Birim testleri |
| R7 | Tekrar ve çelişki ayıklama, ayrımdan önce | G04+05 | Kümeler arası ortak metin = 0 |
| R8 | Tabakalı %70/%15/%15, sabit tohum | G06 | Oran ve deterministiklik testi |
| R9 | TF-IDF yalnızca eğitim verisinde | G07 | Pipeline testi |
| R10 | Sözcük ve karakter TF-IDF | G07–G08 | Deney kaydı |
| R11 | Logistic Regression + Multinomial NB | G08 | Deney kaydı |
| R12 | LR için sınıf ağırlıklandırması | G08 | Deney kaydı |
| R13 | Hiperparametre seçimi doğrulama kümesinde | G08–G09 | Test kümesi kilidi |
| R14 | Bağımsız test: Macro-F1, weighted-F1, sınıf bazlı P/R/F1, karışıklık matrisi (+ accuracy) | G10 | `reports/metrics/` |
| R15 | Puan–metin tutarsızlığı elle inceleme | G11 | Kodlanmış örneklem |
| R16 | Kod, ETL/SQL, veri sözlüğü, model karşılaştırması, final raporu | G13–G15 | Teslim kontrol listesi |
| R17 | Yapay zekâ kullanım beyanı | G14 | README + rapor |

## 4. Bilimsel güvenceler

- Test kümesi yalnızca G10'da, dondurulmuş modellerle **bir kez** kullanılır.
  Hiperparametre, öznitelik, eşik seçimi yalnızca doğrulama kümesinde yapılır.
- Tekilleştirme normalize metin (`clean_text`) üzerinden ve ayrımdan **önce** yapılır.
  Farklı sınıfa düşen yinelenen metinler modellemeden çıkarılır, Silver'da işaretlenir
  ve G11'de incelenir. Her adımda sınıf bazında düşen kayıt sayısı raporlanır.
- Azınlık sınıfı örnekleri başarıyı artırmak amacıyla silinmez.
- Türkçeye duyarlı küçük harf dönüşümü (İ→i, I→ı); durak sözcükleri çıkarılmaz
  ("değil", "yok", "hiç", "ama" korunur); kök bulma uygulanmaz.
- Çoğunluk sınıfı tabanı, accuracy'nin yetersizliğini göstermek için raporlanır.
- Araştırma sorusu için en iyi sözcük ve karakter modelleri test kümesinde
  bootstrap %95 güven aralığı ve McNemar testiyle karşılaştırılır.
- Etiketler puandan türetilmiş vekil etiketlerdir; sınırlılık olarak raporlanır.
- Hiçbir metrik önceden vaat edilmez; tüm sayılar `reports/metrics/` dosyalarından alınır.

## 5. Deney matrisi

**Zorunlu**

| Grup | Ayarlar |
|---|---|
| Taban | DummyClassifier (en sık sınıf) |
| Sözcük TF-IDF | ngram (1,1) / (1,2); min_df {2, 3}; sublinear_tf {F, T} |
| Karakter TF-IDF | `char_wb` ngram (2,4) / (2,5) / (3,5); min_df {2, 3}; sublinear_tf {F, T} |
| Logistic Regression | C ∈ {0,25; 0,5; 1; 2; 4; 8}; class_weight {None, balanced} |
| Multinomial NB | alpha ∈ {0,01; 0,03; 0,1; 0,3; 1} |

**Opsiyonel (öncelik sırasıyla):** birleşik sözcük+karakter TF-IDF, LinearSVC,
ComplementNB, doğrulama kümesinde sınıf eşiği ayarı, ASCII katlama varyantı,
ürün ayrık dayanıklılık analizi (yalnızca eğitim+doğrulama), max_features sınırları.

## 6. Görev sırası

| Görev | İçerik | Tür |
|---|---|---|
| G01 | Kurulum, sanal ortam, yerel Git | Zorunlu |
| G02 | Veri edinme ve kaynak doğrulama | Zorunlu |
| G03 | Veri kalitesi ve keşifsel analiz, 978 tanımı | Zorunlu |
| G04+05 | Türkçe ön işleme + Bronze/Silver/Gold ETL + S1–S3 (birleştirildi) | Zorunlu |
| G06 | Tabakalı ayrım, sızıntı denetimi | Zorunlu |
| G07 | TF-IDF ve çoğunluk tabanı | Zorunlu |
| G08 | Zorunlu modeller, doğrulama tabanlı seçim | Zorunlu |
| G09 | Ek başarı deneyleri | Opsiyonel |
| G10 | Dondurulmuş modellerle tek seferlik test, hata analizi | Zorunlu |
| G11 | Puan–metin tutarsızlığı incelemesi | Zorunlu |
| G12 | Streamlit demo | İkincil |
| G13 | Çalıştırılabilir notebooklar, görseller | Zorunlu |
| G14 | Araştırma raporu ve dokümantasyon | Zorunlu |
| G15 | Bağımsız denetim, yeniden üretim, GitHub hazırlığı (push yalnızca onayla) | Zorunlu |

Paralel yürütülebilir: G10–G11 sonrasında G12, G13 ve G14 taslağı.
Gecikmede ilk ertelenecekler: G09, ardından G12.

## 7. Bekleyen kullanıcı kararları

- G11: Elle inceleme örneklemi insan tarafından kodlanır; aksi hâlde
  "yapay zekâ destekli inceleme" olarak açıkça belirtilir.
- G14: Raporun kapsamı ve yayımlanacak biçimi.
- G15: GitHub depo adı, görünürlüğü ve kod lisansı; push için açık onay.
