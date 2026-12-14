# G11 — Hata Analizi ve Açıklanabilirlik

> Analiz, G10'da dondurulmuş **G092-T02** modelinin bağımsız test tahminleri üzerinde yapıldı. Bu analize
> dayanarak model, eşik veya ön işleme değiştirilmedi.
>
> Alt grup tanımları sezgisel düzenli ifadelerdir. Bulgular ilişkiseldir; nedensellik iddia edilmez.

## 1. Hata akışları (test, toplam 1.302 hata, hata oranı %8,2)

| Akış (gerçek → tahmin) | Sayı | Hatalar içindeki pay | Yüksek güvenli pay | Yorum |
|---|---:|---:|---:|---|
| Olumlu → Nötr | 464 | %35,6 | %12 | 4 yıldızlı yorumlar ağırlıkta (276). Çoğunlukla düşük güvenli ve sınırda kalan durumlar |
| Nötr → Olumlu | 302 | %23,2 | %60 | 3 yıldızlı ama metni açıkça olumlu yorumlar; zayıf etiket şüphesi |
| Olumsuz → Nötr | 176 | %13,5 | %7 | 2 yıldızlı yorumlarda yoğun (100) |
| Nötr → Olumsuz | 159 | %12,2 | %53 | 3 yıldızlı ama metni olumsuz yorumlar |
| Olumlu → Olumsuz | 129 | %9,9 | %53 | 4–5 yıldız verilmiş ama metni şikâyet içeren yorumlar |
| Olumsuz → Olumlu | 72 | %5,5 | %65 | Kutuplar arası en ciddi hata; yüksek güvenli olanlar etiket–metin uyuşmazlığına işaret eder |

**Otomatik hata kategorileri:**

| Kategori | Sayı | Pay |
|---|---:|---:|
| Düşük güvenli belirsiz tahmin | 658 | %50,5 |
| Yüksek güvenli uyuşmazlık (etiket ya da model hatası; insan incelemesi gerekir) | 383 | %29,4 |
| Orta güvenli hata (olası model hatası) | 162 | %12,4 |
| Çelişkili etiket grubu (zayıf etiket şüphesi) | 99 | %7,6 |

Bu kategoriler otomatik olarak atanmıştır. Bir hatanın gerçekten model hatası mı yoksa etiket tutarsızlığı mı
olduğu ancak insan etiketlemesiyle belirlenebilir. **Bu projede insan etiketlemesi yapılmamıştır.**

İnsan incelemesi için 60 kayıtlık, kategorilere göre tabakalanmış bir çalışma formu hazırlandı:
`artifacts/evaluation/g11/insan_inceleme_formu.csv`. Formda ham metin bulunduğu için Git dışında tutulur.

## 2. Alt grup performansı (test)

| Alt grup | n | Accuracy | Macro-F1 | G091-010 Macro-F1 |
|---|---:|---:|---:|---:|
| Tüm test | 15.946 | 0,918 | **0,677** | 0,652 |
| 1–3 kelime | 2.927 | 0,925 | 0,698 | 0,716 |
| 4–8 kelime | 6.126 | 0,928 | 0,666 | 0,638 |
| 9–20 kelime | 5.093 | 0,910 | 0,661 | 0,639 |
| 21+ kelime | 1.800 | 0,901 | 0,699 | 0,633 |
| Olumsuzluk ifadesi var | 2.982 | 0,841 | 0,688 | 0,648 |
| Zıtlık bağlacı var (ama, fakat…) | 2.021 | 0,785 | 0,617 | 0,569 |
| Emoji var | 1.361 | 0,969 | 0,594 | 0,616 |
| Tekrarlı harf var | 368 | 0,973 | 0,658 | 0,656 |
| Türkçe karaktersiz yazım | 667 | 0,883 | 0,614 | 0,566 |
| Çelişkili etiket grubu | 659 | 0,850 | 0,590 | 0,548 |

**Yıldıza göre doğruluk:**

| Yıldız | Doğruluk | n |
|---|---:|---:|
| 1 | 0,795 | 577 |
| 2 | 0,579 | 309 |
| 3 | 0,404 | 773 |
| 4 | 0,826 | 1.864 |
| 5 | 0,978 | 12.423 |

Tek sınıflı alt gruplarda (örneğin yalnızca 1 yıldızlı yorumlar) precision anlamsız olduğundan yalnızca
doğruluk (recall) raporlanmıştır.

**Bulgular:**

- **Zıtlık bağlacı** en zor alt gruptur: Macro-F1 0,617, accuracy 0,785. Hem olumlu hem olumsuz ifade içeren
  yorumlar, tek etiketli üç sınıflı şemayla temsil edilmekte zorlanır. BERTurk burada klasik modele göre
  +0,048 avantaj sağlar.
- **Olumsuzluk ifadeleri** ve **uzun yorumlar**, BERTurk'ün bağlam modelleme avantajının en net görüldüğü
  gruplardır (21+ kelimede +0,066).
- **Çok kısa (1–3 kelime) yorumlarda** klasik model biraz daha iyidir (0,716 / 0,698). Bu yorumlarda bağlam
  yoktur ve kelime düzeyindeki kalıplar yeterlidir.
- **Emoji** içeren yorumların %97'si doğru sınıflanır, ancak bu alt grupta çok az Nötr örnek vardır (Nötr F1
  0,12). Bu yüzden Macro-F1 düşük görünür; alt grubun küçük sınıf sayıları yorumu sınırlar.
- **Türkçe karaktersiz yazım** ("cok guzel") performansı düşürür (0,614). BERTurk'ün büyük/küçük harf duyarlı
  sözlüğü bu biçimleri daha az görmüştür.
- **2 ve 3 yıldız** en zor yıldız düzeyleridir. 2 yıldızlı yorumların %32'si Nötr tahmin edilir; 3 yıldızlı
  yorumlar iki kutba dağılır. Bu dağılım, yıldızdan türetilmiş etiket sınırlarının metin düzeyinde keskin
  olmadığını gösterir.
- **Çelişkili etiket grupları** (aynı metin farklı yıldızlarla verilmiş) her iki model için de en düşük
  performansı verir. Bu grupta etiketlerin bir kısmı tanım gereği tutarsızdır.

## 3. Güven düzeyi

Yüksek güvenli tahminler (testin %86'sı) %96,7 doğrudur. Düşük güvenli tahminlerde (%9,4) doğruluk %54,6'ya
düşer.

Düşük güvenli hatalar, tüm hataların yarısını oluşturur. Bu nedenle uygulamada düşük güvenli tahminler için
açık bir uyarı ve insan incelemesi önerisi gösterilir.

## 4. Açıklanabilirlik

**BERTurk (G092-T02): kelime çıkarma duyarlılığı.**

- Her kelime metinden çıkarıldığında tahmin edilen sınıfın olasılığındaki düşüş ölçülür.
- Dikkat (attention) ağırlıkları açıklama olarak kullanılmadı.
- Tahmin edilen her sınıftan 120 test yorumunda, en az 8 yorumda geçen kelimelerin ortalama etkisi:

| Tahmin edilen sınıf | En etkili kelimeler |
|---|---|
| Olumsuz | *değil*, *beğenmedim*, *bile*, *beden*, *hiç*, *iade* |
| Nötr | *idare*, *geldi*, *büyük*, *eder*, *ama*, *gibi*, *değil* |
| Olumlu | *güzel*, *iyi*, *ürün*, *teşekkür*, *beğendim* |

Olumlu tahminlerde tek kelimenin etkisi küçüktür (≈0,07). Bu, olumlu sinyalin metne dağıldığını ve
tahminlerin tek kelimeye bağlı olmadığını gösterir.

**G091-010 (doğrusal model): LR katsayıları.**

| Sınıf | En yüksek katsayılı ifadeler |
|---|---|
| Olumsuz | *kalitesiz*, *kötü*, *etmiyorum*, *almayın*, *iade*, *tavsiye etmiyorum* |
| Nötr | *ama*, *pek*, *yani*, *ince*, *az geldi*, *orta*, *idare* |
| Olumlu | *çok iyi*, *harika*, *güzel*, *kaliteli*, *memnunum* |

Nötr sınıfının en güçlü ifadeleri ("ama", "pek", "idare", beden ifadeleri) karışık değerlendirme ve
beden/kalıp sorunlarıdır. Bu, Nötr'ün "duygusuz" değil "karışık ya da çekinceli" yorumları temsil ettiğini
gösterir.

Her iki yöntem de **duyarlılık ve korelasyon ölçüsüdür, nedensel kanıt değildir.**

## 5. Sonuç

Hataların önemli bir bölümü iki kaynağa dayanır:

1. 3 yıldız ve sınır yıldızlardaki (2 ve 4) belirsizlik.
2. Metin ile yıldız arasındaki uyuşmazlık: yüksek güvenli kutuplar arası hatalar ve çelişkili gruplar.

Bu kaynaklar model kapasitesiyle tam olarak giderilemez. Bir sonraki adım, insan tarafından doğrulanmış bir
değerlendirme alt kümesi oluşturmaktır; çalışma formu bu amaçla hazırlandı.

Çıktılar:

- `reports/metrics/error_analysis.json`
- `reports/metrics/error_analysis_subsets.csv`
- `reports/figures/g11/`
