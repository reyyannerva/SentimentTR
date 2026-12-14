-- S4. Araştırma sorusu: En az 200 yorumu olan ürünlerde ortalama yıldız ve olumsuz/nötr yorum payı nasıl farklılaşıyor?
-- Eşik: küçük örneklemli ürünlerin oranları güvenilmez olduğu için en az 200 yorum şartı konur.
-- Uyarı: oranlar yorum oranıdır, benzersiz müşteri oranı değildir (veri setinde müşteri kimliği yoktur).
-- Betimseldir; nedensel yorum yapılmaz. En düşük ortalama yıldızlı 10 ürün listelenir.
SELECT
    product_name                                                                  AS urun,
    COUNT(*)                                                                      AS yorum_sayisi,
    ROUND(AVG(review_rating), 3)                                                  AS ort_yildiz,
    ROUND(100.0 * SUM(CASE WHEN sentiment_label = 'Olumsuz' THEN 1 ELSE 0 END) / COUNT(*), 2) AS olumsuz_yuzde,
    ROUND(100.0 * SUM(CASE WHEN sentiment_label = 'Nötr' THEN 1 ELSE 0 END) / COUNT(*), 2)    AS notr_yuzde,
    ROUND(100.0 * SUM(CASE WHEN sentiment_label = 'Olumlu' THEN 1 ELSE 0 END) / COUNT(*), 2)  AS olumlu_yuzde
FROM gold_model_ready
GROUP BY product_name
HAVING COUNT(*) >= 200
ORDER BY ort_yildiz ASC, yorum_sayisi DESC
LIMIT 10;
