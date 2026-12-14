# Nihai model seçim kararı (G78)

**Karar: Üretim modeli G092-T02 olarak kalır.** Yeni adaylardan hiçbiri terfi kuralını geçmedi. Kural, G57'den beri
değiştirilmeden uygulanıyor ve gevşetilmedi.

## Terfi kuralı

Bir adayın terfi etmesi için dört denetimin hepsini geçmesi gerekir:

1. Validation'da T02'ye göre eşleştirilmiş grup bootstrap (2000 tekrar) ile %95 GA alt sınırı > 0 olmalı **ve** Holm
   düzeltmeli p < 0,05 olmalı.
2. Hiçbir sınıfın F1'i 0,02'den fazla düşmemeli.
3. Nötr Precision düşüşü sınır içinde kalmalı.
4. Dev çapraz uydurma skoru T02'ninkinden yüksek olmalı.

## Sonuç (validation; ofsetler dev'de uyduruldu; test kullanılmadı)

| Aday | Macro-F1 | Δ vs T02 | %95 GA | p_holm | Sınıf düşüşü yok | Nötr P | Dev tutarlı | Terfi |
|---|---|---|---|---|---|---|---|---|
| M9 ölçeksiz yığın + belirsizlik | 0,7004 | +0,0067 | [−0,0030; 0,0164] | 0,85 | ✓ | ✓ | ✓ | **hayır** |
| M0 G70 yığını | 0,6999 | +0,0061 | [−0,0035; 0,0158] | 0,92 | ✓ | ✓ | ✓ | **hayır** |
| M5 anlaşmazlık kapılı uzmanlar | 0,6978 | +0,0040 | [−0,0062; 0,0138] | 1,00 | ✓ | ✓ | ✓ | **hayır** |
| T02 (referans) | 0,6938 | — | — | — | — | — | — | üretimde |

## Gerekçe

- Adaylar yalnız istatistiksel anlamlılık denetiminde kaldı. Aralıkların hepsi sıfırı içeriyor.
- Birleştiriciler 9 modelin ileri geçişini gerektiriyor (≈ 16,6 BERT-base eşdeğeri, tahmin) ve ≈ 4,5 GB yer tutuyor.
  T02 ise 0,44 GB ve CPU'da yorum başına 21 ms (ölçüldü).
- Anlamlı olmayan bir kazanç bu maliyeti haklı çıkarmıyor.
- Grafik: `reports/figures/final_g78/nihai_secim_gerekcesi.png`.

## Dondurulmuş aday yapılandırması (yalnız kayıt amaçlı; dağıtılmadı)

M9'u yeniden üretmek için:

- Komut: `python scripts/g73_g75_meta_deneyler.py M9_olceksiz_yigin+belirsizlik`
- Üyeler: T02, G21-R43, G21-R44, G21-MT, K1b, K2, K2-S43, K3, LEX ve MT5.
- Meta-model: ölçeksiz çok terimli LR, C = 0,01. C iç katlarda seçildi.
- Özellikler: log-olasılıklar (32) ve 13 belirsizlik/anlaşmazlık özeti.
- Tahmin dizileri: `artifacts/evaluation/datacentric/g73_M9_{dev,val}.npy` (git dışı).

## Sahip onayı gerektiren adım

Yeni adayın bağımsız testte değerlendirilmesi sahibin onayına bağlıdır. Test G10 ve G18'de kullanıldığı için böyle
bir sonuç "hiç görülmemiş test" kanıtı olarak sunulamaz. Terfi kuralı geçilmediğinden bu değerlendirme **önerilmez**.
