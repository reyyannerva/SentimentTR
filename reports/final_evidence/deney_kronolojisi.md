# Deney kronolojisi (G00–G80)

Kaynak: git geçmişi (11–14 Aralık 2026) ve `tum_deneyler_envanteri.csv`. Değerler **validation** bölümündendir. Test
yalnız iki kez kullanıldı:

- G10: T02'nin tek ölçümü.
- G18: önceden planlanmış K2 kelime/karakter karşılaştırması.

Her aşamanın karar kuralı kendi raporunda tanımlıdır. G37'den sonraki değerler dev'de uydurulmuş sınıf ofsetiyle
verilmiştir.

| Tarih | Aşama | Ne yapıldı | En iyi validation Macro-F1 | Sonuç |
|---|---|---|---|---|
| 11.12 | G01–G07 | Veri edinme ve doğrulama; EDA; Türkçe ön işleme; Bronze/Silver/Gold SQLite ETL; grup-ayrık 70/15/15 bölme | — | Veri hattı ve bölmeler donduruldu (parmak izi `4aa0b26a…`) |
| 11.12 | G08 | TF-IDF + LR/NB taban modelleri (E00–E06) | 0,6171 (E02, dengeli LR) | Taban çizgisi |
| 11.12 | G09 | 51 TF-IDF optimizasyon adayı (S1–S6) | 0,6532 (G09-049) | Kelime+karakter topluluğu |
| 11.12 | G09.1 | Sıralı, hiyerarşik, e5 gömme, füzyon (19 aday) | 0,6571 (G091-010) | Klasik tavan ≈ 0,66 |
| 11.12 | G09.2 | BERTurk ince ayar (T01, T02), T04 füzyonu | 0,6922 (T02) / 0,6925 (T04) | **T02 seçildi ve donduruldu** |
| 11.12 | G10 | T02 bağımsız test (bir kez) | test **0,6773** | Üretim modeli |
| 12.12 | G17–G29 | Ön kayıtlı protokol, K2 test karşılaştırması, kalibrasyon, sağlamlık, insan inceleme aracı, uygulama | — | Uygulama ve kanıt altyapısı |
| 13.12 | G21 | Tohum 43/44 ve çok görevli (CPU, 250–283 dk) | 0,6950 (MT, ham) | Tohum yayılımı ≈ 0,004; terfi yok |
| 13.12 | G30–G36 | Araştırma çerçevesi, 05 defteri (49 aday; **çalıştırılmadı**) | — | Kodlandı |
| 13.12 | G37 | 06 defteri, Colab GPU: 54 pilot + 11 tam + 4 tohum | 0,6911 (E03, tam) | ZIP kayboldu; yalnız özet metrik kurtarıldı |
| 13.12 | G56 | Eğitim denetimi; donmuş temsil üzerinde 9 yöntem | 0,6937 (Nötr uzmanı, λ = 0) | Hiçbiri T02'yi geçmedi |
| 13–14.12 | G57/G59 | 07 defteri, Colab GPU: Qwen3-0.6B LoRA, BERTurk+TAPT (2 tohum), XLM-R large | 0,6892 (K2) | 3 raporlama hatası düzeltildi (G59) |
| 14.12 | G58–G70 | Veri adli inceleme, P0–P11 ön işleme, Confident Learning, ürün bağlamı, birleştirme | 0,6999 (G70 yığını) | Fark anlamsız; T02 korundu |
| 14.12 | G71–G78 | Tamamlayıcılık analizi; 9 yeni üst-düzey birleştirici; Nötr sınır uzmanları; gürültü farkındalığı | **0,7004 (M9)** | Fark anlamsız (p_holm 0,85); T02 korundu |
| 14.12 | G79–G80 | Kanıt paketi, teknik kapanış | — | — |
| 14.12 | G81 | A60 insan doğrulaması (60 kayıt, tek değerlendirici, YZ danışmanlı) ve analizi; eğitim yok | — (yıldız↔insan uyum 0,733) | R15 karşılandı; T02 korundu |
| 14.12 | G82 | 11 CPU pilotu: M9'dan donmuş T02 temsiline bilgi damıtma (A0–A7); cümle/karşıtlık parçası düzeyinde duygu birleştirme (B0–B2) | 0,6994 (B2); damıtma en iyi 0,6927 | Hiçbiri T02'yi anlamlı geçmedi (tümü p_holm 1,0); T02 korundu |
| 14.12 | G83 | Nihai web entegrasyonu: araştırma haritası, insan doğrulaması sekmesi, gerçek tarayıcı kabulü (30/30); deney yok, eğitim yok | — | 436/436 test; T02 değişmedi |
| 14.12 | G84 | Final rapor kaynak paketi ve yönerge denetimi (13 dosya, 47 şekil, T00–T27 tablolar, 36/36 otomatik değer doğrulaması); deney yok, eğitim yok | — | T02 değişmedi |

Grafik: `reports/figures/final_g78/macro_f1_gelisimi.png`. Test değeri ayrı panelde gösterilir; validation eğrisine
bağlanmaz.
