# Başarısız yöntemler ve nedenleri

"Başarısız", T02'ye karşı anlamlı ve tutarlı bir iyileşme sağlamamak demektir. Ölçüt: validation'da eşleştirilmiş grup
bootstrap ve Holm düzeltmesi; dev ile tutarlılık. Hiçbir sonuç gizlenmedi. Tam liste: `tum_deneyler_envanteri.csv`.

| Yöntem ailesi | Nerede | En iyi sonuç | Neden işe yaramadı (ölçüm / hipotez) |
|---|---|---|---|
| Klasik TF-IDF optimizasyonu (77 aday) | G08–G09.1 | 0,6571 | **Ölçüm:** Sözcük temsili Nötr bağlamını taşımıyor; Nötr F1 ≤ 0,34 |
| Hiyerarşik modeller | G09.1, G37 F01–F03 | 0,6341 / 0,6546 | **Ölçüm:** İlk aşamanın hatası ikinci aşamaya yayılıyor. F01'de Nötr F1 0,112 |
| Dengeleme ve kayıp fonksiyonları (LDAM, focal, SCE, GCE, ertelenmiş ağırlık) | G37 B, C | A00 + 0,005 (pilot) | **Ölçüm:** Kazanç, A00'ın tohum yayılımının (≈ 0,004) içinde kalıyor |
| Farklı kodlayıcılar (BERTurk 128k, ELECTRA, TabiBERT, Cosmos) | G37 D | A00 + 0,008 (pilot), tam koşuda +0,000 | **Ölçüm:** Tam eğitimde D01 0,6845; A00 0,6847 |
| Sıralı / çok görevli (CORN, LDL, CE5) | G21-MT, G37 G | 0,6950 (MT, ham) | **Ölçüm:** Sıra bilgisi 3★ sınırını netleştirmiyor; dev ofsetinden sonra 0,6849 |
| Gürültüye dayanıklı eğitim (yumuşak hedef, OOF ağırlık, veri haritası, müfredat) | G37 I, G63, G73 M7–M8 | I03 0,6833; G73 M8 0,6879 | **Hipotez:** İşaretli kayıtların çoğu gerçek hata değil, dilsel belirsizlik olabilir. İnsan etiketi olmadan ayrılamıyor |
| Donmuş temsilde yeniden öğrenme (cRT, kNN, Nötr uzmanı) | G56 | 0,6937 | **Ölçüm:** Dev, Nötr uzmanına λ = 0 seçti; aynı temsil yeni bilgi taşımıyor |
| Transfer öğrenme (Qwen3-0.6B LoRA, TAPT, XLM-R large) | G57 | 0,6892 | **Ölçüm:** Farklı ön eğitim, Nötr'de farklı hata üretmiyor (G72: G57 modellerinin diğerleriyle hata korelasyonu 0,67–0,83) |
| Qwen3-1.7B | G57 K1 | — | Gradyan denetiminin yanlış negatifi yüzünden **eğitilmedi**. G59'da düzeltildi. G77'de yeniden eğitim gerekçesiz bulundu |
| Türkçe ön işleme görünümleri P1–P11 | G62 | dev + 0,009 (P4) | **Ölçüm:** Yalnız TF-IDF'te küçük kazanç; transformer'a aktarılmadı (G37 P01–P03 ≈ A00) |
| Ürün bağlamı | G65 | dev − 0,008 | **Ölçüm:** Ürün adı ezber yaratıyor; ürün-ayrık katlarda katkı yok |
| Seçici tahmin | G67 | Kabul edilen kayıtlarda 0,66 | Belirsiz kayıtları reddederek Nötr'ü dışarıda bırakıyor; tam veri metriği değil |
| Üst-düzey birleştiriciler (M1–M8) | G73–G75 | 0,6987 (M1) | **Ölçüm:** 9 modelin hataları büyük ölçüde ortak; Nötr kayıtlarının %31,7'sini bütün modeller kaçırıyor |
| Bilgi damıtma (M9 → donmuş T02 temsili; yumuşak, T = 2, sert+yumuşak, sınıf duyarlı, MLP öğrenci) | G82 A2–A7 | 0,6927 (A2) | **Ölçüm:** Öğrenci M9'un T02'ye göre kazancının hiçbirini korumadı (A2 − T02 = −0,001). Öğretmen tahmini yalnız dev'de (7.441 kayıt) var; diğer öğretmenlerin bilgisi T02 temsilinde doğrusal olarak okunamıyor |
| Cümle / karşıtlık parçası düzeyinde duygu birleştirme | G82 B1–B2 | 0,6994 (B2, M9'a göre −0,001) | **Ölçüm:** T02'nin parça puanları, tam metin puanına bilgi eklemedi; hedef dilimde (çok parçalı ve kutup çatışmalı kayıtlar) Macro-F1 T02'nin altında kaldı |
| M9 (ölçeksiz yığın + belirsizlik özellikleri) | G73 | **0,7004** | En yüksek sonuç. T02'ye göre +0,0067, %95 GA [−0,003; 0,016], p_holm 0,85 → anlamlı değil |

Grafik: `reports/figures/final_g78/yontem_kazanclari.png`. G37 çubukları validation'da seçilmiş en iyi pilottur; bu
yüzden iyimserdir.
