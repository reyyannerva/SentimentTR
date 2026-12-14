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
