# S1_yildiz_dagilimi

```sql
-- S1. Araştırma sorusu: Temizlenmiş (Silver/Gold) veri setinde yıldız puanları nasıl dağılıyor?
-- Payda: Gold katmanındaki tüm kayıtlar (birebir tekrarlar ETL'de çıkarılmıştır).
SELECT
    review_rating                                                   AS yildiz,
    COUNT(*)                                                        AS yorum_sayisi,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM gold_model_ready), 2) AS oran_yuzde
FROM gold_model_ready
GROUP BY review_rating
ORDER BY review_rating;
```

**Gerçek çıktı** (5 satır, 9 ms):

| yildiz | yorum_sayisi | oran_yuzde |
|---|---|---|
| 1 | 3917 | 3.68 |
| 2 | 1987 | 1.87 |
| 3 | 5157 | 4.85 |
| 4 | 12325 | 11.59 |
| 5 | 82918 | 78.0 |
