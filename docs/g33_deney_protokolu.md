# G33 — İleri Optimizasyon Bilimsel Deney Protokolü

**Kayıt bilgisi:**

- Bu protokol, **hiçbir yeni aday değerlendirilmeden önce** yazıldı ve 2026-12-13 tarihinde depoya işlendi.
- Önceki G17 protokolünün ([g17_deney_protokolu.md](g17_deney_protokolu.md)) ölçütlerini korur.
- Gerekçelendirilmiş eklemeler §5'te belirtilmiştir.

## 1. Veri ve değişmezler

- Tek denetimli veri: projenin Trendyol veri seti (Bronze / Silver / Gold değişmez).
- Bölme parmak izi `4aa0b26a…7aaa`; dışa aktarım SHA-256 `275733f3…8161`.
- Etiket eşlemesi sabittir: 1–2★ Olumsuz, 3★ Nötr, 4–5★ Olumlu.
- Örnekleme, sınıf ağırlığı, kayıp değişikliği ve gürültü ağırlığı **yalnızca eğitim (fit)** kümesine uygulanır.
  Önseller yalnızca fit sayılarından hesaplanır.
- Dev, validation ve test dağılımları hiçbir koşulda değiştirilmez veya dengelenmez.
- Dış veri, sentetik yorum, LLM etiketi, etiket değiştirme ve zor örnek silme yasaktır.

## 2. Kümelerin rolleri

| Küme | Boyut | Rol | Bağımsızlık |
|---|---:|---|---|
| fit | 66.968 | Eğitim | — |
| dev | 7.441 | Kontrol noktası / erken durdurma, ağırlık ve τ seçimi, kalibrasyon uydurma | Train içi grup-ayrık; aday sıralamasında kullanılır |
| validation | 15.949 | Aday–referans karşılaştırması (önceden kaydedilmiş ölçütlerle) | **Bağımsız değil**: G08'den beri seçimde kullanıldı → sonuçlar "geliştirme sonucu" |
| özgün test | 15.946 | Dondurulmuş bağımsız değerlendirme (G10, tek sefer) | **Kilitli**: Colab paketinde yok; yeni adaylar test edilmez |

**Bağımsız test bulunmaması (açık sınırlılık):**

- Veri kısıtı (yeni veri eklenemez) ve önceki kullanımlar nedeniyle yeni adaylar için *dokunulmamış* bir test kümesi
  kurulamaz.
- Train'in yeniden karıştırılması bağımsız test **değildir**.
- Bu nedenle yeni sonuçların hepsi geliştirme sonucu olarak raporlanır.
- Bir aday yükseltme ölçütlerini sağlasa bile özgün test üzerinde tekrar tekrar ölçülmez.
- Akademik raporda T02'nin özgün test sonucu (Macro-F1 0,6773) tek bağımsız test sonucu olarak kalır. Yeni bir modelin
  test sonucu ancak kullanıcı **tek seferlik, önceden ilan edilmiş** bir değerlendirmeyi açıkça onaylarsa raporlanabilir;
  bu da "test kümesine ikinci bakış" olarak belgelenir.

## 3. Karşılaştırılabilirlik

- Referans **A01**, T02 tarifiyle aynı koşucuda, aynı veriyle, aynı tokenizer, uzunluk (72), parti (32), optimizer
  (AdamW, 2e-5), zamanlayıcı (doğrusal, %6 ısınma), epok (3), sabır (2), dev'e göre kontrol noktası ve aynı tohumla (42)
  eğitilir.
- Adaylar referanstan yalnızca kayıt defterinde açıkça yazılan alanlarda farklıdır.
- Pilot (alt küme) skorları yalnızca **kendi aralarında** sıralanır; tam veri sonuçlarıyla karşılaştırılmaz ve seçime
  girmez.
- GPU (fp16 / bf16) ve CPU (fp32) koşuları sayısal olarak birebir aynı olmaz. Referans A01 de GPU'da eğitildiği için
  karşılaştırma aynı donanım sınıfında yapılır.

## 4. İstatistik

- **Eşleştirilmiş grup-bootstrap:** 2.000 tekrar; birim `text_group_id`; Macro-F1 ve sınıf F1 farkı, %95 GA.
- **Çoklu karşılaştırma:** tek yönlü bootstrap p değeri (aday ≤ referans), aday sayısı üzerinde **Holm–Bonferroni**.
- **Tohum:** en iyi aday ve A01 için 43 ve 44 tohumları (CONFIRMATION). Ortalama ± std raporlanır.
- McNemar yalnızca doğruluk farkını sınar; Macro-F1 kanıtı yerine geçmez.

## 5. Yükseltme ölçütleri

Hepsi sağlanmalı. Koddaki karşılığı: `sentimenttr.research.selection.CRITERIA`.

1. Validation Macro-F1 ≥ referans + 0,01. Tek tohumlu adayda referans, T02 tarifinin bilinen tohum dağılımının **üst
   değeri**dir: max(0,6922; A01).
2. Hiçbir sınıfta F1 düşüşü > 0,01. Olumlu F1 korunur.
3. Dengeli doğruluk referanstan düşük değil.
4. Grup-bootstrap %95 GA alt sınırı > 0 **ve** Holm düzeltmeli p < 0,05. *(Ek: G17'de çoklu karşılaştırma düzeltmesi
   yoktu; bu turda aday sayısı çok olduğu için eklendi.)*
5. Dev Macro-F1 de referanstan yüksek (iki geliştirme kümesinde tutarlılık). *(Ek: tek kümeye aşırı uyumu engeller.)*
6. Sıcaklık ölçekleme sonrası validation ECE ≤ 0,05 (sıcaklık dev'de uydurulur). *(Ek: kalibrasyon ölçütü.)*
7. CPU tek yorum gecikmesi medyanı ≤ 60 ms; model ≤ 1,5 GB. Ölçülmeden aday uygun sayılmaz.
8. CONFIRMATION yapıldıysa: tohum ortalaması da referansın tohum ortalaması + 0,01 eşiğini sağlamalı.

**Sonuç kuralları:**

- Hiçbir aday ölçütleri sağlamazsa **G092-T02 korunur**.
- Seçim dağıtımı otomatik değiştirmez. Entegrasyon (G36) ayrı, doğrulanmış bir adımdır.

## 6. Aşamalar ve durma koşulu

| Aşama | İçerik | Nerede |
|---|---|---|
| 1. Ucuz tanılama | Sonradan τ, kalibrasyon, topluluk fırsatları, alt grup hataları | Yerel (tamamlandı, [g32](g32_kok_neden_analizi.md)) |
| 2. Pilot | `QUICK_PILOT` profili: %35 tabakalı alt küme, 2 epok, 12 deney | Colab |
| 3. Tam eğitim | `PRIORITY_EXPERIMENTS` (10 deney) + `FULL_TRAINING` (Aile J, otomatik) | Colab |
| 4. Doğrulama | `CONFIRMATION`: en iyi dev adayı + A01, tohum 43/44 | Colab |
| 5. Durma | Ölçütler sağlanmıyorsa, kazanç azalıyorsa veya GPU bütçesi (4–6 sa) bittiyse dur | — |

**Aile J birleşim kuralı:** Bir aile, ancak dev'de A01'i en az +0,005 geçerse birleşime girer. Zayıf yöntemler
körlemesine birleştirilmez.

## 7. Raporlama

- Her deney için tüm metrikler raporlanır: doğruluk, macro P/R/F1, weighted F1, dengeli doğruluk, sınıf P/R/F1/destek,
  en düşük sınıf F1, karışıklık matrisi, tahmin dağılımı, ECE, Brier, NLL, AURC, süre, GPU belleği ve boyut.
- Çok görevli deneylerde yıldız metrikleri de raporlanır: doğruluk, Macro-F1, yıldız bazlı P/R/F1, MAE, QWK, komşu
  doğruluk ve karışıklık matrisi.
- Başarısız ve reddedilen deneyler de gerekçesiyle raporlanır.
- Hiçbir sınıf düşüşü gizlenmez.
