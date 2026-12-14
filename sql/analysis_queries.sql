-- Yıldız puanı dağılımı
SELECT review_rating, review_count, percentage
FROM analysis_star_rating_distribution
ORDER BY review_rating;

-- Puandan türetilen duygu sınıfı dağılımı
SELECT sentiment_label, review_count, percentage
FROM analysis_sentiment_distribution
ORDER BY CASE sentiment_label
    WHEN 'Olumsuz' THEN 1
    WHEN 'Nötr' THEN 2
    WHEN 'Olumlu' THEN 3
END;

-- Ürün başına yorum ve memnuniyet özetleri
SELECT product_name, review_count, average_rating,
       positive_count, neutral_count, negative_count, positive_percentage
FROM analysis_product_statistics
ORDER BY review_count DESC, product_name;

-- Sınıfa göre özgün ve temiz metin uzunluğu
SELECT sentiment_label, review_count, average_raw_char_len, average_clean_char_len
FROM analysis_average_review_length
ORDER BY CASE sentiment_label
    WHEN 'Olumsuz' THEN 1
    WHEN 'Nötr' THEN 2
    WHEN 'Olumlu' THEN 3
END;

-- Benzersiz metin ve çelişki grupları
SELECT * FROM analysis_duplicate_conflicts;

-- Bronze/Silver kayıt muhasebesi
SELECT * FROM analysis_bronze_silver_accounting;

-- G06 öncesinde split ataması NULL olmalıdır
SELECT COUNT(*) AS gold_record_count,
       SUM(CASE WHEN split IS NULL THEN 1 ELSE 0 END) AS unassigned_split_count
FROM gold_model_ready;
