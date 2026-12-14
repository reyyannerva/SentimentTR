# S4_urun_duzeyi

```sql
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
```

**Gerçek çıktı** (10 satır, 71 ms):

| urun | yorum_sayisi | ort_yildiz | olumsuz_yuzde | notr_yuzde | olumlu_yuzde |
|---|---|---|---|---|---|
| Mavi Kalp Desenli Kadın Patik Çorap 5 Çift Çorap Seti RNNKS-70 | 343 | 3.379 | 33.24 | 12.24 | 54.52 |
| İkili Fırsat Eşofman Seti Paça Lastik Rahat Giyim Jogger YUSTEX2TSY1 | 291 | 3.405 | 29.9 | 13.4 | 56.7 |
| Göğüs Dikleştirici Ve Göğüs Ucu Kapatıcı Hayalet Sütyen NİKA27364 | 338 | 3.524 | 28.4 | 15.09 | 56.51 |
| Kadın Siyah Yırtmaçlı Etek Görünümlü Şık Deniz Şortu AJM9009 | 508 | 3.77 | 21.06 | 15.35 | 63.58 |
| Kadın Beyaz Likralı Düz Uzun Disko Tayt Modoo3597 | 513 | 3.864 | 20.66 | 12.28 | 67.06 |
| Kadın Siyah Beyaz Ten 3 Lü Basic Regular Ip Askılı Pamuk Ribana Atlet 1001-3 | 376 | 3.891 | 20.48 | 9.84 | 69.68 |
| Lazer Kesim Yüksek Bel Tekli Şort -otr4000 OTR4000 | 223 | 3.906 | 20.63 | 6.73 | 72.65 |
| Lacivert Ekstra Yüksel Bel Dar Paça Toparlayıcı Pantolon jgyüksekbeldarpaça-1 | 262 | 3.943 | 19.85 | 11.45 | 68.7 |
| Dikişsiz Göğüs Kaldırma Bant Görünmez Örtüsü Silikon Straplez Push Up Sütyen mgvgb1 | 268 | 3.944 | 16.79 | 13.43 | 69.78 |
| Kadın Beyaz Tesettür Boyunluk Simit Yaka TYC00147045563 | 235 | 3.945 | 20.0 | 8.09 | 71.91 |
