# S2_duygu_dagilimi

```sql
-- S2. Araştırma sorusu: Yıldızdan türetilen duygu sınıfları (1–2 Olumsuz, 3 Nötr, 4–5 Olumlu) ne kadar dengesiz?
-- Payda: Gold kayıtları. Ek sütun: her sınıfın en küçük sınıfa oranı (dengesizlik göstergesi).
WITH sinif AS (
    SELECT sentiment_label, COUNT(*) AS n
    FROM gold_model_ready
    GROUP BY sentiment_label
)
SELECT
    sentiment_label                                          AS duygu,
    n                                                        AS yorum_sayisi,
    ROUND(100.0 * n / (SELECT SUM(n) FROM sinif), 2)         AS oran_yuzde,
    ROUND(1.0 * n / (SELECT MIN(n) FROM sinif), 2)           AS en_kucuk_sinifa_orani
FROM sinif
ORDER BY CASE sentiment_label WHEN 'Olumsuz' THEN 1 WHEN 'Nötr' THEN 2 ELSE 3 END;
```

**Gerçek çıktı** (3 satır, 10 ms):

| duygu | yorum_sayisi | oran_yuzde | en_kucuk_sinifa_orani |
|---|---|---|---|
| Olumsuz | 5904 | 5.55 | 1.14 |
| Nötr | 5157 | 4.85 | 1.0 |
| Olumlu | 95243 | 89.59 | 18.47 |
