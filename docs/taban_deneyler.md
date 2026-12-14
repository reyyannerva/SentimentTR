# TF-IDF Temsilleri ve Taban Deneyleri (G07–G08)

Tüm sayılar `reports/metrics/feature_summary.json` ve `baseline_experiments.json`
dosyalarından alınmıştır. Değerlendirme **yalnızca doğrulama (validation)** bölümünde
yapılmıştır; test bölümünün metinleri okunmamıştır.

## Yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m sentimenttr.training
```

Çalıştırma önce `require_complete_splits()` ile atamaların tamlığını, ardından G06 atama
fingerprint'ini (`4aa0b26a…f7aaa`) hem yeniden hesaplayarak hem de `etl_metadata` ile
karşılaştırarak doğrular. Fingerprint yalnızca kimlik/split sütunlarından hesaplanır.
Geliştirme yükleyicisi `test` bölümünü istemeyi reddeder.

## G07 — Temsiller

Girdi yalnızca G04 `clean_text`; hedef yalnızca `sentiment_label`. Puan, ürün adı,
kimlikler ve çelişki bayrakları özellik olarak kullanılmaz. Vektörleştiriciler yalnızca
eğitimde fit edilir, doğrulama yalnızca dönüştürülür. Çıkarımda ham metne aynı G04
`preprocess_text_series` uygulanır.

| Temsil | Yapılandırma | Sözlük | Train matrisi | Yoğunluk | Fit (sn) |
|---|---|---:|---|---:|---:|
| Kelime | 1–2 gram, `min_df=2`, `sublinear_tf`, `lowercase=False`, belirteç deseni `\w+` veya tek noktalama/emoji | 77.053 | 74.409 × 77.053 | %0,022 | 5,4 |
| Karakter | `analyzer="char"` 3–5 gram, `min_df=2`, `sublinear_tf`, `lowercase=False` | 162.561 | 74.409 × 162.561 | %0,114 | 29,4 |

Matrisler seyrek (`float32` CSR) tutulur ve her temsil bir kez hesaplanıp ilgili tüm
sınıflandırıcılarda yeniden kullanılır. Sözlük sınırı gerekmedi.

## G08 — Deneyler (validation, n = 15.949)

Sabit hiperparametreler: Lojistik Regresyon `C=1.0`, `solver="lbfgs"`, `max_iter=1000`,
`random_state=42`; dengeli sürüm `class_weight="balanced"` (yalnızca eğitim etiketlerinden);
Multinomial NB `alpha=1.0`. Yeniden örnekleme yapılmadı. Tüm modeller uyarısız yakınsadı.

| Deney | Model | Accuracy | Macro-F1 | Weighted-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu |
|---|---|---:|---:|---:|---:|---:|---:|
| E00 | Çoğunluk tabanı | 0,8959 | 0,3150 | 0,8466 | 0,000 | 0,000 | 0,945 |
| E01 | Kelime + LR | 0,9214 | 0,6005 | 0,9059 | 0,629 | 0,212 | 0,961 |
| **E02** | **Kelime + dengeli LR** | 0,8560 | **0,6171** | 0,8806 | 0,641 | 0,283 | 0,928 |
| E03 | Kelime + MNB | 0,9019 | 0,3851 | 0,8610 | 0,202 | 0,005 | 0,948 |
| E04 | Karakter + LR | 0,9211 | 0,5904 | 0,9046 | 0,632 | 0,178 | 0,961 |
| E05 | Karakter + dengeli LR | 0,8480 | 0,6049 | 0,8750 | 0,609 | 0,282 | 0,924 |
| E06 | Karakter + MNB | 0,8992 | 0,3656 | 0,8567 | 0,142 | 0,008 | 0,947 |

Sınıf bazlı precision/recall ve karışıklık matrisleri JSON raporundadır.

## Bulgular

- **Geçici doğrulama lideri:** E02 (Macro-F1 0,6171). Nihai model G09 sonrasında seçilecektir.
- **Dengeli ağırlık** Accuracy'yi düşürürken (≈ −6,5 yp) Nötr recall'u 0,14 → 0,49 ve
  Olumsuz recall'u 0,53 → 0,72'ye çıkarır; Macro-F1 artar. En yüksek Accuracy'li model
  (E01) en iyi model değildir.
- **Nötr sınıfı** en zor sınıftır (en iyi F1 ≈ 0,28). Dengeli modellerde Nötr precision
  ≈ 0,20'dir: 1.343 Olumlu kayıt Nötr olarak tahmin edilmiştir.
- **MNB**, bu dengesizlikte ve `alpha=1.0` ile neredeyse her şeyi Olumlu'ya atar
  (Nötr recall < %0,4); tabanın yalnızca biraz üzerindedir.
- **Kelime vs karakter:** Bu ilk yapılandırmada kelime TF-IDF tüm sınıflandırıcılarda
  biraz daha iyidir (LR: 0,6005 vs 0,5904; dengeli LR: 0,6171 vs 0,6049) ve daha hızlıdır.
  Fark küçüktür; G09'da ayarlı karşılaştırma ile yeniden değerlendirilmelidir.

## Artefaktlar (yerel, Git dışında)

`artifacts/models/g08/` (~18 MB): `vectorizers/{word,char}_tfidf.joblib` (her temsil tek
kopya), `models/E00…E06_*.joblib` ve deney → temsil eşlemesini, fingerprint'i ve tohumu
içeren `manifest.json`. Yükleme: `sentimenttr.training.load_experiment("E02")`; ham metin
tahmini: `predict_texts([...], "E02")`. Sözlükler yorum parçaları içerdiği için yerel tutulur.

## Sınırlamalar

- Hiperparametreler sabittir; ayarlama G09'a bırakılmıştır.
- Etiketler yıldız puanından türetilen zayıf denetimdir; Nötr sınıfındaki karışıklığın bir
  kısmı etiket belirsizliğinden kaynaklanabilir (G11).
