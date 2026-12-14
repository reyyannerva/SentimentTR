# G83 — Canlı demo kılavuzu (1–2 dakika)

**Başlatma:** `start_sentimenttr.bat` → http://localhost:8501. Uygulama yereldir ve CPU'da çalışır; internet gerekmez.
Tahminler T02 modelinden alınır ve gerçektir. Aşağıdaki sonuçlar 14.12.2026'da aynı modelle alınmıştır.

## Akış

| Süre | Sayfa | Yapılacak | Söylenecek ana mesaj |
|---|---|---|---|
| 0:00–0:15 | **Genel Bakış** | Üç değer kartını ve test KPI'larını gösterin. | "Türkçe yorumları olumsuz, nötr ve olumlu olarak sınıflandırıyor. Bağımsız testte doğruluk 0,918, Macro-F1 0,677." Yüksek doğruluğun sınıf dengesizliğinden de kaynaklandığını (%89,6 olumlu) belirtin. Macro-F1 bu nedenle ana ölçüttür. |
| 0:15–0:45 | **Akıllı Yorum Analizi** | 1) "Karışık: ürün iyi, kargo kötü" → Nötr, düşük güven. 2) **Zor örnek: ironi** → model *Olumlu %94* diyor. Açıklama "harika" ve "tebrikler" sözcüklerini gösteriyor. | "İroniyi yakalayamıyor; bu bilinen bir sınırlama. Hatayı gizlemiyoruz, açıklama bize nedenini gösteriyor." |
| 0:45–1:05 | **Toplu Yorum Analizi** | `examples/demo_yorumlari.csv` dosyasını yükleyin (sayfadaki düğmeyle de indirilebilir) → **Toplu analizi başlat**. | 30 satır, 29 analiz, 1 geçersiz. Puan ile metin arasında uyumsuzluk 5/26. Düşük güvenli tahminler insan incelemesine yönlendirilir. Sonuçlar CSV olarak indirilebilir. |
| 1:05–1:30 | **Model Laboratuvarı** | Önce **Araştırma haritası** sekmesi (224 deney, 13 aile), ardından **Nihai seçim**. | "M9 validation'da 0,7004 ile daha yüksek, ancak fark anlamlı değil ve 16,6 kat daha maliyetli. Önceden kaydedilen ölçütlerle T02 korundu." |
| 1:30–1:50 | **İnsan doğrulaması (G81)** sekmesi | KPI'ları gösterin. | "60 kayıt, tek değerlendirici, yapay zekâ danışmanlı. Yıldız etiketi insanla %73 uyuşuyor; 3★'da bu oran %25. T02 bu kayıtlarla eğitildiği için T02 satırı iyimserdir." |
| (isteğe bağlı) | **Sistem ve Güvenilirlik** | **Özetleri doğrula** düğmesine basın. | "16/16 korunan dosya eşleşiyor. 436 test geçti." |

**Gösterilecek sınırlamalar:** ironi hatası ve 3★/Nötr zorluğu. İkincisi için "Zor örnek: ortalama değerlendirme"
kullanılabilir: model Olumsuz %67 diyor, güven düşük.

## Beklenen gerçek sonuçlar (T02)

| Hazır örnek | Tahmin | Güven |
|---|---|---|
| Karışık: ürün iyi, kargo kötü | Nötr (%76) | Düşük |
| Çekinceli: beden sorunu | Nötr (%66) | Düşük/Orta |
| Zor örnek: ironi | Olumlu (%94) — **yanlış** | Orta |
| Zor örnek: ortalama değerlendirme | Olumsuz (%67) — **yanlış**, beklenen Nötr | Düşük |
| Girdi denetimi: anlamsız metin | Reddedilir ("sözcüklerin hiçbiri eğitim verisinde görülmedi") | — |

## Çevrimdışı durum

- Tüm tahminler, grafikler ve tablolar internetsiz çalışır. Bu, dış adresler engellenerek gerçek tarayıcıda
  doğrulandı (`reports/figures/uygulama_final/masaustu/112_cevrimdisi_yorum_analizi.png`).
- İnternet yoksa yalnızca kenar çubuğundaki gezinme **simgeleri** boş görünür. Sayfa adları ve işlevler etkilenmez.

## Yedek plan (uygulama açılmazsa)

1. Önce `start_sentimenttr.bat` ile yeniden başlatmayı deneyin. Port doluysa başlatıcı ikinci bir sunucu açmaz; tarayıcıda
   http://localhost:8501 adresini yenileyin.
2. Model yüklenemezse uygulama hafif modele (G091) geçer ve bunu kenar çubuğunda belirtir. Demo bu durumda da sürer.
3. Uygulama hiç açılmazsa ekran görüntüleriyle aynı akışı anlatın: `reports/figures/uygulama_final/masaustu/`.

   | Sıra | Dosya |
   |---|---|
   | 1 | `101_genel_bakis.png` |
   | 2 | `102_yorum_analizi_karisik.png` |
   | 3 | `102_yorum_analizi_ironi.png` |
   | 4 | `102_yorum_analizi_anlamsiz.png` |
   | 5 | `103_toplu_analiz.png` |
   | 6 | `104_urun_analitigi.png` |
   | 7 | `107_lab_arastirma_haritasi.png` |
   | 8 | `106_lab_nihai_secim.png` |
   | 9 | `108_lab_insan_dogrulamasi.png` |
   | 10 | `111_sistem.png` |

   Mobil ve tablet görünümleri `mobil/` ve `tablet/` klasörlerindedir.

## Demo öncesi kontrol (2 dk)

- [ ] `start_sentimenttr.bat` çalıştı; kenar çubuğunda "Model hazır · yerel CPU" ve "Etkin model: G092-T02" yazıyor.
- [ ] Projeksiyonda tarayıcı yakınlaştırması %100–110.
- [ ] `examples/demo_yorumlari.csv` erişilebilir durumda.
- [ ] İlk tahmin bir kez denendi (model belleğe yüklendi; sonraki tahminler < 1 sn).
