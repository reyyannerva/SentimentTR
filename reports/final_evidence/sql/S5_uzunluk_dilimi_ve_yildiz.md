# S5_uzunluk_dilimi_ve_yildiz

```sql
-- S5. Araştırma sorusu: Yorum uzunluğu arttıkça ortalama yıldız ve olumsuz/nötr yorum payı nasıl değişiyor?
-- Uzunluk dilimleri temizlenmiş metnin karakter sayısına göredir. İlişki betimseldir (korelasyon ≠ nedensellik).
WITH dilim AS (
    SELECT
        CASE
            WHEN char_len < 20  THEN '1: 0-19'
            WHEN char_len < 50  THEN '2: 20-49'
            WHEN char_len < 100 THEN '3: 50-99'
            WHEN char_len < 200 THEN '4: 100-199'
            ELSE                     '5: 200+'
        END AS uzunluk_dilimi,
        review_rating,
        sentiment_label
    FROM gold_model_ready
)
SELECT
    uzunluk_dilimi,
    COUNT(*)                                                                          AS yorum_sayisi,
    ROUND(AVG(review_rating), 3)                                                      AS ort_yildiz,
    ROUND(100.0 * SUM(CASE WHEN sentiment_label = 'Olumsuz' THEN 1 ELSE 0 END) / COUNT(*), 2) AS olumsuz_yuzde,
    ROUND(100.0 * SUM(CASE WHEN sentiment_label = 'Nötr' THEN 1 ELSE 0 END) / COUNT(*), 2)    AS notr_yuzde
FROM dilim
GROUP BY uzunluk_dilimi
ORDER BY uzunluk_dilimi;
```

**Gerçek çıktı** (5 satır, 103 ms):

| uzunluk_dilimi | yorum_sayisi | ort_yildiz | olumsuz_yuzde | notr_yuzde |
|---|---|---|---|---|
| 1: 0-19 | 15677 | 4.621 | 4.02 | 4.87 |
| 2: 20-49 | 38712 | 4.627 | 4.39 | 4.71 |
| 3: 50-99 | 29644 | 4.565 | 6.14 | 4.91 |
| 4: 100-199 | 17140 | 4.527 | 7.33 | 4.94 |
| 5: 200+ | 5131 | 4.441 | 9.71 | 5.24 |
