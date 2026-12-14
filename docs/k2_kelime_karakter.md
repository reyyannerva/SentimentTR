# K2 — Kelime ve Karakter TF-IDF Karşılaştırması (önceden planlanmış test değerlendirmesi)

Kaynaklar: `reports/metrics/k2_word_char_test.json`, `reports/metrics/k2_word_char_test.csv` · Modül: `src/sentimenttr/k2_comparison.py`

## Protokol

- **Kaynak plan:** Karşılaştırma `docs/g00_uygulama_plani.md` §4'te tanımlanmıştı, ancak G10'da yapılmadı.
- **Zamanlama ve onay:** Kullanıcının açık onayıyla 2026-12-12'de, test sonuçlarının G10'da görülmesinden **sonra**, tek seferlik olarak yapıldı.
- **Modeller:** G08'de dondurulmuş E01–E06; yeniden eğitim, ayar veya seçim yok. Artefaktların son değişiklik zamanı 2026-12-11 18:51, ilk test erişimi (G10) 22:31.
- **Ön koşul:** Dondurulmuş modellerin validation sonuçları `baseline_comparison.csv` ile birebir yeniden üretildi; test ancak bu kontrolden sonra okundu.
- **Kullanım sınırı:** Sonuç hiçbir model seçimi veya kararında kullanılmaz.
- **İstatistik yöntemi:**
  - Eşleştirilmiş grup bootstrap: `text_group_id`, 2.000 tekrar, %95 yüzdelik aralık; Macro-F1, doğruluk ve sınıf F1 farkları için.
  - McNemar kesin binom testi: eşleştirilmiş **doğruluk** farkı için. Macro-F1'i doğrudan sınamaz.
  - 3 karşılaştırma üzerinde Holm düzeltmesi.

## Test sonuçları (15.946 kayıt)

| Model | Acc | Macro-F1 | Weighted-F1 | Dengeli acc | F1 Olumsuz | F1 Nötr | F1 Olumlu |
|---|---|---|---|---|---|---|---|
| E01 Kelime + LR | 0,9205 | 0,5883 | 0,9048 | 0,5407 | 0,595 | 0,208 | 0,962 |
| E04 Karakter + LR | 0,9210 | 0,5910 | 0,9055 | 0,5475 | 0,603 | 0,208 | 0,962 |
| E02 Kelime + dengeli LR | 0,8638 | 0,6195 | 0,8857 | 0,7002 | 0,618 | 0,307 | 0,934 |
| E05 Karakter + dengeli LR | 0,8508 | 0,6088 | 0,8770 | 0,7042 | 0,611 | 0,290 | 0,925 |
| E03 Kelime + MNB | 0,9012 | 0,3785 | 0,8597 | 0,3679 | 0,183 | 0,005 | 0,948 |
| E06 Karakter + MNB | 0,8995 | 0,3693 | 0,8576 | 0,3624 | 0,148 | 0,013 | 0,947 |

Sınıf bazında kesinlik ve duyarlılık ile karışıklık matrisleri JSON dosyasındadır.

Dikkat çeken örüntü:

- Dengeli LR, Nötr duyarlılığını %50'ye çıkarıyor (her iki temsil için 0,503).
- Bunun bedeli Olumlu→Nötr hatası: kelime modelinde 1.181, karakter modelinde 1.354.

## Eşleştirilmiş karşılaştırmalar (kelime − karakter)

| Karşılaştırma | ΔMacro-F1 [%95 GA] | ΔAcc [%95 GA] | McNemar (yalnız kelime doğru / yalnız karakter doğru) | p (kesin) | p (Holm) |
|---|---|---|---|---|---|
| **E02 − E05 (birincil)** | **+0,0106 [+0,0007; +0,0210]** | +0,0130 [+0,0069; +0,0203] | 699 / 492; OR 1,42 | 2,2·10⁻⁹ | 6,5·10⁻⁹ |
| E01 − E04 | −0,0027 [−0,0140; +0,0084] | −0,0006 [−0,0026; +0,0015] | 133 / 142; OR 0,94 | 0,63 | 0,63 |
| E03 − E06 | +0,0091 [−0,0037; +0,0214] | +0,0017 [+0,0004; +0,0031] | 74 / 46; OR 1,61 | 0,013 | 0,027 |

Birincil karşılaştırmada sınıf F1 farkları:

| Sınıf | Fark [%95 GA] |
|---|---|
| Olumsuz | +0,006 [−0,013; +0,025] |
| Nötr | +0,017 [−0,000; +0,035] |
| Olumlu | +0,008 [+0,005; +0,013] |

## Araştırma sorusunun cevabı

**Soru:** Türkçe ürün yorumlarında kelime mi, karakter TF-IDF mi daha iyi?

**Değerlendirilen koşullar:**

- Kelime: 1–2 gram, `min_df = 2`.
- Karakter: 3–5 gram.
- Lojistik regresyon (LR) ve Multinomial NB (MNB).
- Tek bir ayar noktası.

**Cevap:**

1. **Karakter TF-IDF'in üstün olduğuna dair kanıt yok.**
2. **Dengeli LR (birincil karşılaştırma):** Kelime TF-IDF küçük ama istatistiksel olarak ayırt edilebilir bir üstünlük gösteriyor:
   - Macro-F1 +0,011; GA alt sınırı +0,0007'ye çok yakın.
   - Doğruluk +1,3 yüzde puan; McNemar p < 10⁻⁸.
   - Pratik etki küçük: yaklaşık 1 Macro-F1 puanı.
3. **Standart LR:** İki temsil arasında fark yok.
4. **MNB:** İki temsil de pratikte kullanılamaz (Macro-F1 < 0,38). Fark yalnızca doğrulukta küçük.
5. **Validation ile tutarlılık:**
   - Sonuçlar validation örüntüsüyle uyumlu: kelime ≥ karakter.
   - G09'da dengeli SVC ile iki temsil eşitti (0,6332'ye karşı 0,6333).
   - Birleşik kelime + karakter temsili her ikisinden de iyiydi (0,653).
   - Bu bulgular iki temsilin **tamamlayıcı** olduğunu gösteriyor.
6. **Maliyet:** Karakter temsili 2,1 kat daha fazla özellik içeriyor (162.561'e karşı 77.053) ve 3–5 kat daha uzun eğitim süresi gerektiriyor.

**Sonuç:** Değerlendirilen koşullarda kelime TF-IDF eşit ya da hafifçe daha iyi ve daha ucuz. Karakter TF-IDF'in yazım hatalarına dayanıklılık avantajı bu veri setinde genel başarıya yansımıyor.

**Sınırlılıklar:**

- Test kümesi bu karşılaştırmadan önce G10'da görülmüştü. Karşılaştırma önceden planlanmıştı ve modeller o tarihten önce dondurulmuştu; yine de sonuç "doğrulayıcı" değil, "önceden planlanmış raporlama" olarak sunulmalıdır.
- Hiperparametreler yalnızca bir noktada değerlendirildi.
