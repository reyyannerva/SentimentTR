-- S3. Araştırma sorusu: Yorum uzunluğu (karakter, temizlenmiş metin) duygu sınıfına göre değişiyor mu?
-- Not: SQLite'ta yerleşik medyan yoktur; ortalama aykırı uzun yorumlardan etkilenir, bu yüzden en az/en çok ve
-- 20 karakterden kısa yorumların payı da verilir.
SELECT
    sentiment_label                                                     AS duygu,
    COUNT(*)                                                            AS yorum_sayisi,
    ROUND(AVG(char_len), 2)                                             AS ort_karakter,
    MIN(char_len)                                                       AS en_kisa,
    MAX(char_len)                                                       AS en_uzun,
    ROUND(100.0 * SUM(CASE WHEN char_len < 20 THEN 1 ELSE 0 END) / COUNT(*), 2) AS kisa_yorum_yuzde
FROM gold_model_ready
GROUP BY sentiment_label
ORDER BY CASE sentiment_label WHEN 'Olumsuz' THEN 1 WHEN 'Nötr' THEN 2 ELSE 3 END;
