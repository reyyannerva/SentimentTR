# G24 — Sağlamlık ve açıklanabilirlik denetimi

## 1. Önceden kayıtlı ölçütler (çalıştırmadan önce yazıldı)

Bu bölüm, `examples/davranis_v2.tsv` ve ölçütler sonuçlar görülmeden önce Git'e işlendi. Sonuçlar §3'e eklenir;
ölçütler sonuç görüldükten sonra değiştirilmez. Tüm metinler sentetiktir (veri setinden alınmamıştır).

| Kod | Sınama | Kapsam | Geçme ölçütü |
|---|---|---|---|
| R-V1 | G16 davranış seti (v1) regresyonu | 80 madde | Önceki uyum sayısından düşüş yok; değişen her madde listelenir |
| R-MFT | v2 asgari işlev (açık kategoriler) | olumlu_net, olumsuz_net, olumsuzlama, gunluk_dil, ascii_yazim, yazim_hatasi, emoji, cok_kisa ("Normal" hariç), uzun, kargo_vs_urun | Beklenen etiket oranı ≥ %85 |
| R-GATE | Girdi kapısı | gecersiz, desteklenmeyen | %100 doğru işaretleme |
| R-HARD | Zor kategoriler | ironi, karisik, notr_cekinceli, satici_vs_urun, alakasiz, olgusal | Yalnızca raporlanır, eşik yok |
| R-INV | Değişmezlik (etiket korunmalı) | R-MFT'de doğru tahmin edilen maddeler × 4 dönüşüm: Türkçe karakter katlama, küçük harf, noktalama silme, harf uzatma | Her dönüşümde etiket değişim oranı ≤ %10 |
| R-DIR | Yönlü sınama | Olumlu açık maddelere olumsuz cümle eki; olumsuz açık maddelere olumsuz pekiştirici ek | İlgili sınıf olasılığının yanlış yönde > 0,01 değişme oranı ≤ %10 |
| R-DET | Belirlenimcilik | Tüm v2 | Tekrar çalıştırmada aynı etiket ve olasılık |
| R-EXP | Açıklama sadakati (silme sınaması) | R-MFT'de doğru, ≥ 4 kelimeli maddeler | En etkili 2 kelimenin birlikte silinmesi, rastgele 2 kelimenin silinmesinden (5 çekiliş ortalaması) daha fazla olasılık düşüşü yaratır: maddelerin ≥ %70'inde |

Notlar:
- Kelime silme (occlusion) açıklaması nedensel değildir; R-EXP yalnızca açıklamanın modelin kendi davranışıyla
  tutarlılığını sınar. Kelimeler tek tek silinerek sıralandığı için ikili silme sınaması kısmen bağımsız bir denetimdir.
- Dikkat (attention) ağırlıkları açıklama olarak kullanılmaz.
- Sınama, etkin model (dondurulmuş G092-T02 + sıcaklık kalibrasyonu + girdi kapısı) ile uygulama servis katmanı
  üzerinden yapılır.

## 2. Yöntem

`python -m sentimenttr.robustness` → `reports/metrics/g24_saglamlik.json` (metin içermez; yalnızca madde kimlikleri ve
sayılar). Ayrıntılı tahminler yerelde `artifacts/evaluation/g24/` altında tutulur.

## 3. Sonuçlar

Çalıştırma: 2026-12-12, etkin model G092-T02 + sıcaklık kalibrasyonu + girdi kapısı, süre 49 sn (CPU).

| Kod | Sonuç | Ölçüt | Durum |
|---|---|---|---|
| R-V1 | 67 / 80 uyumlu (G16: 70 / 80) | düşüş yok | **Karşılanmadı** (açıklama aşağıda) |
| R-MFT | 31 / 32 = %96,9 | ≥ %85 | Karşılandı |
| R-GATE | 3 / 3 | %100 | Karşılandı |
| R-INV katlama | 1 / 31 etiket değişimi (%3,2) | ≤ %10 | Karşılandı |
| R-INV küçük harf | 0 / 31 | ≤ %10 | Karşılandı |
| R-INV noktalama | 0 / 31 | ≤ %10 | Karşılandı |
| R-INV harf uzatma | 0 / 31 | ≤ %10 | Karşılandı |
| R-DIR | 0 / 30 ihlal | ≤ %10 | Karşılandı |
| R-DET | aynı çıktı | — | Karşılandı |
| R-EXP | 27 / 28 = %96,4 (ortalama düşüş: en etkili 2 kelime 0,318; rastgele 2 kelime 0,063) | ≥ %70 | Karşılandı |

**R-V1 neden karşılanmadı?** Önceden kayıtlı ölçüt "uyum sayısında düşüş yok" idi ve formel olarak karşılanmadı. Değişen beş
maddenin tamamı girdi kapısından kaynaklanır; modelin sınıf tahmini hiçbir maddede değişmedi:

- G16 setindeki Almanca cümle, rastgele harf dizisi ve yalnızca rakamdan oluşan metin artık "Desteklenmeyen" veya
  "Geçersiz" olarak işaretleniyor. G16 beklentisi bu maddeler için yalnızca bir duygu sınıfını kabul ediyordu (o sırada
  kapı yoktu), bu nedenle uyum sayısı 3 azaldı. Bu, kapının amaçlanan davranışıdır; ancak ölçüt sonradan değiştirilmedi.
- İki geçersiz madde (önceden yanlışlıkla Olumlu/Olumsuz) artık doğru biçimde reddediliyor.

**Başarısız ve zor maddeler**

- v2-17 ("Ne … ne …" olumsuzlama yapısı) Olumlu tahmin edildi: "ne … ne …" bağlacı modelce olumsuzluk olarak
  yakalanmıyor.
- v2-12 Türkçe karakterler katlandığında ("Kokusu cok agir, cildimde kizariklik yapti") etiketi değişti.
- İroni (2 madde) iki kez de yanlış: model yüzeydeki olumlu kelimelere dayanıyor. Bu, G16 bulgusuyla tutarlıdır.
- Olumlu yorumlara olumsuz cümle eklendiğinde 15 maddenin 9'unda etiket değişti ve hiçbir maddede Olumlu olasılığı
  artmadı. Model karşıt cümleye duyarlıdır.

**Açıklama (R-EXP).** Kelime silme yöntemiyle en etkili bulunan iki kelimenin birlikte silinmesi, rastgele iki kelimenin
silinmesinden ortalama 5 kat daha büyük olasılık düşüşü yarattı. Bu sonuç, açıklamanın modelin kendi davranışıyla
tutarlı olduğunu gösterir; nedensel bir açıklama ya da insan yorumuyla uyum kanıtı değildir. Açıklama artık arayüzde
gösterilen kalibre olasılıklarla hesaplanmaktadır.

**Sınırlamalar.** Setler küçüktür (v1 80, v2 48 madde) ve sentetiktir; tek kaynaktan (yapay zekâ desteğiyle, bu çalışma için) yazılmıştır, bağımsız biçimde hazırlanmamıştır. Oranlar
gösterge niteliğindedir; genel bir sağlamlık garantisi değildir.

