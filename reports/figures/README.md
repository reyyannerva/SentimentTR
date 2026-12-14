# Şekiller

| Klasör | İçerik |
|---|---|
| `eda/` | Keşifsel veri analizi şekilleri (bazıları ham, bazıları Silver veriden; altyazıda belirtilmelidir) |
| `g10/` | Bağımsız test: model karşılaştırması, karışıklık matrisi, güvenilirlik diyagramı |
| `g11/` | Hata analizi: hata akışları, yıldıza göre doğruluk, alt gruplar, sözcüksel katsayılar |
| `rapor/` | Validation karşılaştırmaları, öğrenme eğrileri, genelleme açığı |
| `final_g78/`, `final_g81/`, `final_g82/` | Yöntem aileleri, nihai seçim, etiket kalitesi, insan doğrulaması |
| `sistem/` | Sistem mimarisi |
| `uygulama_final/` | Uygulamanın güncel ekran görüntüleri (masaüstü, tablet, mobil; G83 tarayıcı kabulü) |
| `uygulama/` | Önceki sürümün ekran görüntüleri (eski belgeler bunlara atıf yapar) |

G52, G70 ve G80 tarayıcı kabullerinin ekran görüntüsü setleri (`uygulama_g52/`, `uygulama_g70/`, `uygulama_g80/`)
yerini `uygulama_final/` setine bırakmıştır. Bu setler yerelde arşivlenir ve depoda yayımlanmaz. Eski raporlarda bu
klasörlere verilen yollar tarihsel kayıttır. Kabul sonuçları JSON olarak `reports/final_evidence/uygulama/`
altında durmaktadır.
