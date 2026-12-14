-- S1. Araştırma sorusu: Temizlenmiş (Silver/Gold) veri setinde yıldız puanları nasıl dağılıyor?
-- Payda: Gold katmanındaki tüm kayıtlar (birebir tekrarlar ETL'de çıkarılmıştır).
SELECT
    review_rating                                                   AS yildiz,
    COUNT(*)                                                        AS yorum_sayisi,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM gold_model_ready), 2) AS oran_yuzde
FROM gold_model_ready
GROUP BY review_rating
ORDER BY review_rating;
