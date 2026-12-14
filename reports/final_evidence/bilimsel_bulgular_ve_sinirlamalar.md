# Bilimsel bulgular ve sınırlamalar

Her bulgu ya **[ÖLÇÜLDÜ]** (sayısı bir artefakttan yeniden hesaplanabilir) ya da **[HİPOTEZ]** (veriyle tutarlı, fakat
insan doğrulaması veya ek deney olmadan kanıtlanmamış) olarak işaretlenmiştir. G81'de sınırlı insan kanıtıyla sınanan
bulgular **[G81]** notuyla güncellendi (A60: 60 kayıt, fit bölümü, tek değerlendirici, yapay zekâ danışmanlı).

## 1. Bulgular

1. **[ÖLÇÜLDÜ] Başarım tavanı ≈ 0,70 validation Macro-F1.**
   - 224 gerçek deney yapıldı (G82'nin 11 pilotu dahil; G82 adaylarının hiçbiri T02'yi anlamlı geçmedi).
   - Klasik modeller 0,62–0,66, tek transformer modeller 0,68–0,70, birleştiriciler 0,70'te kaldı.
   - En iyi sonuç M9: 0,7004. T02 test sonucu 0,6773.
   - Kaynak: `nihai_model_karsilastirmasi.csv`.
2. **[ÖLÇÜLDÜ] Nötr hataları modelden bağımsızdır.**
   - Validation'daki Nötr kayıtların %31,7'sini 9 modelin **hiçbiri** doğru sınıflamıyor.
   - Bu 9 model; TF-IDF, BERTurk ve tohumları, TAPT, XLM-R large ve Qwen3-0.6B'den oluşuyor.
   - Hata göstergeleri arasındaki korelasyon 0,66–0,85.
   - Kaynak: `reports/data_centric_research/g72_tamamlayicilik.json`.
3. **[ÖLÇÜLDÜ] Nötr Precision tavanı taban oranından gelir.**
   - Validation'da Olumlu sınıfı Nötr'ün 18,5 katı.
   - Olumlu kayıtların yalnız %3,2'sinin Nötr'e kayması 461 yanlış pozitif üretiyor.
   - Buna karşılık Nötr'ün doğru pozitif sayısı yalnız 354.
   - Recall 0,80'e çıksa ve bu kayma oranı değişmese, Precision en fazla ≈ 0,49 olurdu.
   - Bu yüzden Nötr F1 ≥ 0,80 hedefine **mevcut hata profiliyle** ulaşmak güçtür. Bu koşullu bir hesaptır;
     kanıtlanmış bir matematiksel üst sınır değildir (G82 düzeltmesi). Kayma oranını düşüren bir model bu
     hesabın dışında kalır.
   - Kaynak: `g74_notr_analizi.json`.
4. **[ÖLÇÜLDÜ] Yıldız etiketi metinle sık çelişir.**
   - Confident Learning işaret payı: 2★ %42, 3★ %33, 4★ %25,5, 5★ %4,6.
   - Normalleştirilmiş metni aynı olan Nötr kayıtlarda çoğunluk oyu bile Nötr'ü %21,6 oranında bulabiliyor.
   - Kaynak: `g63_etiket_kalitesi.json`.
   - **[G81] Kısmen desteklendi.** İnsan ↔ yıldız uyuşmazlığı: 1★ %8, 2★ %17, 3★ %75, 4★ %33, 5★ %0. Orta yıldızlardaki
     çelişki desteklendi; ancak otomatik işaretin 2★ > 3★ sıralaması desteklenmedi (2★ abartılıyor, 3★ küçümseniyor).
5. **[HİPOTEZ] Tavanın ana nedeni etiket tanımıdır.**
   - 3★ "memnuniyet" ile metindeki "dilsel duygu" farklı kavramlardır.
   - Bulgu 2–4 bununla tutarlıdır.
   - Ancak işaretli kayıtların ne kadarının gerçek etiket hatası olduğu, ne kadarının meşru belirsizlik olduğu insan
     etiketi olmadan bilinemez.
   - **[G81] Kısmen desteklendi, yeniden ifade edildi.** 3★ kayıtların yalnız 3/12'si insanca Nötr (6 Olumsuz, 3 Olumlu);
     yıldız etiketinin insana göre Nötr F1'i 0,29. Fakat insanın algıladığı memnuniyet de 3★ ile eşleşmiyor
     (memnuniyet sınıfı ↔ yıldız uyumu 0,763 ≈ dilsel duygu ↔ yıldız 0,733). Daha doğru ifade: **3★ puanı, metinden
     okunabilen memnuniyeti zayıf yansıtır; Nötr sınıfı metinle zayıf tanımlanmıştır.** Kaynak: `g81_insan_dogrulamasi.json`.
   - **[G81] Desteklendi (küçük n).** Kaydı görmemiş OOF TF-IDF+LR yıldızdan ayrıldığında değerlendirici 10/20 kayıtta
     modelle, 7/20 kayıtta yıldızla aynı. Karışık duygu insan-Nötr kayıtların %67'sinde işaretli. İroni (1/60) ve yetersiz
     bilgi (0/60) bu örneklemde önemli hata kaynağı değil.
6. **[ÖLÇÜLDÜ] Birleştirme kalibrasyonu belirgin biçimde iyileştirir, ama Macro-F1'i iyileştirmez.**
   - ECE: T02 0,0258 → M9 0,0039.
   - Nötr PR-AUC: 0,295 → 0,326.
   - Macro-F1 farkı +0,0067 ve anlamlı değil.
7. **[ÖLÇÜLDÜ] Daha uzun eğitim ve daha büyük model kazanç sağlamadı.**
   - Örnekler: G21 CPU 280 dk, G57 XLM-R large 47 dk, G37 11 tam koşu.
   - Grafik: `reports/figures/final_g78/egitim_suresi_basarim.png`.
8. **[ÖLÇÜLDÜ] Hiyerarşik ayrıştırma Nötr'e zarar verir.**
   - G37 F01'de Nötr F1 0,112.
   - Sınıf koşullu olasılıkların tutarlı birleşimi (G73 M6) bile anlamlı fark üretmedi.
9. **[ÖLÇÜLDÜ] Standartlaştırma, log-olasılık yığınlamada zarar verir.**
   - BASE ölçeksiz 0,7113 → ölçekli 0,7066 (dev).
   - Bu, G73'teki M1 sonucunun yanlış yorumlanmasını önledi (G74 ablasyonu).

## 2. Sınırlamalar

- **İnsan doğrulaması sınırlı.** G81'de yalnız A60 (60 kayıt) etiketlendi: tek değerlendirici (proje sahibi), bazı
  kayıtlarda yapay zekâ (ChatGPT) danışmanlığı; bağımsız ya da kör insan etiketlemesi değildir. Örneklem fit bölümünden
  ve yıldız-tabakalıdır; oranlar tüm veri setine doğrudan genellenmez, T02 karşılaştırması örneklem-içidir. Değerlendiriciler
  arası uyum ölçülmedi. Genel etiket hatası oranı hâlâ model tabanlı tahmindir.
- **Test kümesi önceden görüldü.** G10 ve G18'de kullanıldı. Yeni bir adayın test sonucu "hiç görülmemiş test" kanıtı
  sayılamaz.
- **Meta-model küçük veride eğitildi.** Dev 7.441 kayıt, 365 Nötr. Fit üzerinde transformer OOF tahmini yok, çünkü
  temel modeller fit'te eğitildi. Bu yüzden meta-model varyansı yüksek.
- **Dev tamamen bağımsız değil.** Temel modeller kontrol noktası seçiminde dev'i kullandı. Dev skorları iyimser; bu
  nedenle karar validation'da verildi.
- **G37 artefaktları kayıp.** Ağırlıklar ve logitler yok; yalnız özet metrikler kurtarıldı. Bu modeller birleştiriciye
  katılamadı.
- **Literatür kısıtlı.** Aynı veri setini kullanan hakemli bir çalışma bulunamadı. Tam metinler indirilemedi; yalnız
  arama özetleri kullanıldı.
- **Lisans doğrulanamadı.** Veri setinin MIT lisans etiketi G40'tan beri yeniden doğrulanamadı
  (`reports/final_evidence/veri/g40_veri_kaynagi_lisans_etik.md`).
- **Maliyet sayıları kısmen tahmin.** Birleştiricilerin çıkarım maliyeti parametre oranına dayalı tahmindir. Yalnız
  T02 ölçülmüştür: 21 ms/yorum, CPU.
